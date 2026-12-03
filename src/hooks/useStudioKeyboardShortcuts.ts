import { useEffect, useRef } from "react";
import type { AnchorOverride, AnchorOverrideMode, Finger, NoteEvent } from "../domain/types";
import { createLocalMidiNoteEvent, QWERTY_TO_MIDI, type MidiInputEvent } from "../midi/webMidi";

export interface UseStudioKeyboardShortcutsOptions {
  popoverOpen: boolean;
  selectedNote: NoteEvent | null;
  anchors: Record<string, AnchorOverride>;
  handleSetAnchor: (noteUid: string, finger: Finger, mode: AnchorOverrideMode) => void;
  closeAllModals: () => void;
  routeGuidedKeyboardEvent: (e: KeyboardEvent) => boolean;
  triggerCoachAction: () => boolean;
  togglePlayPause: () => void;
  handleMidiInputEventRef: React.RefObject<(event: MidiInputEvent) => void>;
}

export function useStudioKeyboardShortcuts({
  popoverOpen,
  selectedNote,
  anchors,
  handleSetAnchor,
  closeAllModals,
  routeGuidedKeyboardEvent,
  triggerCoachAction,
  togglePlayPause,
  handleMidiInputEventRef,
}: UseStudioKeyboardShortcutsOptions) {
  const latestRef = useRef({
    closeAllModals,
    routeGuidedKeyboardEvent,
    triggerCoachAction,
    togglePlayPause,
    handleSetAnchor,
  });
  latestRef.current = {
    closeAllModals,
    routeGuidedKeyboardEvent,
    triggerCoachAction,
    togglePlayPause,
    handleSetAnchor,
  };

  useEffect(() => {
    const activeQwertyMidis = new Map<string, number>();

    const onKeyDown = (e: KeyboardEvent) => {
      const targetEl = e.target as HTMLElement | null;
      const tag = targetEl?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || targetEl?.isContentEditable) {
        return;
      }
      if (e.key === "Escape") {
        latestRef.current.closeAllModals();
        return;
      }
      if (latestRef.current.routeGuidedKeyboardEvent(e)) {
        if (e.code === "Space" || e.key === " ") {
          e.preventDefault();
        }
        return;
      }
      if (
        e.key.toLowerCase() === "g" &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !e.repeat &&
        latestRef.current.triggerCoachAction()
      ) {
        return;
      }
      if ((e.code === "Space" || e.key === " ") && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        if (!e.repeat) {
          latestRef.current.togglePlayPause();
        }
        return;
      }
      if (
        popoverOpen &&
        selectedNote &&
        !selectedNote.isTieStop &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey
      ) {
        if (e.key >= "1" && e.key <= "5") {
          const finger = Number(e.key) as Finger;
          const mode = anchors[selectedNote.noteUid]?.mode ?? "phrase";
          latestRef.current.handleSetAnchor(selectedNote.noteUid, finger, mode);
          return;
        }
      }

      if (!e.metaKey && !e.ctrlKey && !e.altKey && !e.repeat) {
        const keyLower = e.key.toLowerCase();
        const mappedMidi = QWERTY_TO_MIDI[keyLower];
        if (mappedMidi !== undefined) {
          activeQwertyMidis.set(keyLower, mappedMidi);
          handleMidiInputEventRef.current(createLocalMidiNoteEvent("qwerty", mappedMidi, 96));
        }
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      const keyLower = e.key.toLowerCase();
      const mappedMidi = activeQwertyMidis.get(keyLower) ?? QWERTY_TO_MIDI[keyLower];
      if (mappedMidi !== undefined && activeQwertyMidis.has(keyLower)) {
        activeQwertyMidis.delete(keyLower);
        handleMidiInputEventRef.current(createLocalMidiNoteEvent("qwerty", mappedMidi, 0));
      }
    };

    const onBlur = () => {
      for (const midi of activeQwertyMidis.values()) {
        handleMidiInputEventRef.current(createLocalMidiNoteEvent("qwerty", midi, 0));
      }
      activeQwertyMidis.clear();
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, [popoverOpen, selectedNote, anchors, handleMidiInputEventRef]);
}
