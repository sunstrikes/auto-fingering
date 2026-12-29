import { useEffect, useMemo, useRef, useState } from "react";
import { buildMeasureRiskSummaries } from "../components/MarginRiskGutter";
import type { AnchorMarkerInfo } from "../components/ScoreViewer";
import { sortWarningsForNavigation } from "../components/warningUtils";
import type {
  AnchorOverride,
  AnchorOverrideMode,
  Finger,
  Hand,
  HandSpanProfile,
  PriorMode,
  ScoreDocument,
  ScoreRepairOption,
  ScoreRepairSuggestion,
  TransitionCue,
} from "../domain/types";
import type { MxlContainer } from "../musicxml/mxl";
import { parseMusicXml } from "../musicxml/parser";
import {
  applyAllScoreRepairsStepped,
  applyScoreRepairToXml,
  type BatchScoreRepairProgress,
  type BatchScoreRepairSelection,
  type ScoreRepairBatchMode,
} from "../musicxml/repairWriter";
import type { ExportFormat } from "../musicxml/scoreSession";
import { remapAnchorState, type AnchorState } from "../persistence/anchorDrafts";
import type { PriorLoadProgress } from "../prior/loader";
import { applyAnchorOverridesToSlices, localResolveFingering } from "../solver/localResolve";
import { computeNextAnchorState, useStudioStore } from "../store/useStudioStore";
import { createSolverClient, SolverCancelledError, type SolverClient } from "../workers/solverClient";
import type { PlaybackEngine } from "../audio/playbackEngine";

export interface UseStudioScoreControllerOptions {
  solverClientFactory?: () => SolverClient;
  playbackEngineRef: React.RefObject<PlaybackEngine | null>;
  closePopover: () => void;
}

export function useStudioScoreController({
  solverClientFactory = createSolverClient,
  playbackEngineRef,
  closePopover,
}: UseStudioScoreControllerOptions) {
  const solverClientRef = useRef<SolverClient | null>(null);
  const [isResolving, setIsResolving] = useState<boolean>(false);
  const [priorLoading, setPriorLoading] = useState<boolean>(false);
  const [priorProgress, setPriorProgress] = useState<PriorLoadProgress | null>(null);
  const [priorFallbackReason, setPriorFallbackReason] = useState<string | null>(null);
  const modelRequest = useRef(0);
  const repairRunIdRef = useRef(0);
  const repairAbortRef = useRef<AbortController | null>(null);
  const [repairPanelOpen, setRepairPanelOpen] = useState<boolean>(false);
  const [isApplyingRepair, setIsApplyingRepair] = useState<boolean>(false);
  const [repairProgress, setRepairProgress] = useState<BatchScoreRepairProgress | null>(null);
  const [dismissedRepairIds, setDismissedRepairIds] = useState<Set<string>>(() => new Set());

  const rawXmlText = useStudioStore((s) => s.rawXmlText);
  const isSingleStaff = useStudioStore((s) => s.isSingleStaff);
  const singleStaffHand = useStudioStore((s) => s.singleStaffHand);
  const handSpanProfile = useStudioStore((s) => s.handSpanProfile);
  const ignoreExistingFingerings = useStudioStore((s) => s.ignoreExistingFingerings);
  const scoreDoc = useStudioStore((s) => s.scoreDoc);
  const solveResult = useStudioStore((s) => s.solveResult);
  const anchors = useStudioStore((s) => s.anchors);
  const removedRawAnchorUids = useStudioStore((s) => s.removedRawAnchorUids);
  const selectedNoteUid = useStudioStore((s) => s.selectedNoteUid);

  useEffect(() => {
    const client = solverClientFactory();
    solverClientRef.current = client;
    return () => {
      client.dispose();
      solverClientRef.current = null;
    };
  }, [solverClientFactory]);

  useEffect(() => {
    setDismissedRepairIds(new Set());
  }, [rawXmlText]);

  useEffect(() => {
    // Cancel any in-flight stepped batch repair if score or solver inputs change.
    repairRunIdRef.current += 1;
    repairAbortRef.current?.abort();
    repairAbortRef.current = null;
    setRepairProgress(null);
    setIsApplyingRepair(false);
  }, [rawXmlText, scoreDoc, handSpanProfile, isSingleStaff, singleStaffHand]);

  useEffect(() => {
    return () => {
      repairRunIdRef.current += 1;
      repairAbortRef.current?.abort();
      repairAbortRef.current = null;
    };
  }, []);

  const solveScore = async (
    score: ScoreDocument,
    profile: HandSpanProfile,
    ignoreAnchors: boolean,
    state: AnchorState,
  ) => {
    const client = solverClientRef.current;
    if (!client) throw new SolverCancelledError();
    const store = useStudioStore.getState();
    store.setStatus("正在计算指法...");
    const slicesToSolve = applyAnchorOverridesToSlices(
      score.onsetSlices,
      state.anchors,
      state.removedRawAnchorUids,
      ignoreAnchors,
    );

    const request = ++modelRequest.current;
    const isModelAssist = store.priorLambda > 0;
    setPriorLoading(isModelAssist);
    setPriorFallbackReason(null);
    setPriorProgress(null);

    let result;
    try {
      result = await client.solve(slicesToSolve, profile, {
        ignoreExistingFingerings: false,
        ...(score.slurSpans ? { slurSpans: score.slurSpans } : {}),
        ...(score.pedalIntervals ? { pedalIntervals: score.pedalIntervals } : {}),
        ...(isModelAssist
          ? {
              priorMode: store.priorMode,
              lambda: store.priorLambda,
              ...(store.customModelBaseUrl ? { customModelBaseUrl: store.customModelBaseUrl } : {}),
              onPriorProgress: (prog) => {
                if (modelRequest.current === request) setPriorProgress(prog);
              },
            }
          : {}),
      });
    } finally {
      if (request === modelRequest.current) setPriorLoading(false);
    }

    if (request === modelRequest.current) setPriorFallbackReason(result.priorFallbackReason ?? null);

    return result;
  };

  const solveAndRender = async (
    nextDoc: ScoreDocument,
    nextRawXml: string,
    nextFileName: string,
    nextFormat: ExportFormat,
    nextMxl: MxlContainer | undefined,
    profile: HandSpanProfile,
    ignoreAnchors: boolean,
  ) => {
    playbackEngineRef.current?.stop();
    const store = useStudioStore.getState();
    const result = await solveScore(nextDoc, profile, ignoreAnchors, store);
    store.setSolvedScore({
      scoreDoc: nextDoc,
      rawXmlText: nextRawXml,
      mxlContainer: nextMxl,
      fileName: nextFileName,
      exportFormat: nextFormat,
      solveResult: result,
    });
  };

  const reSolveScore = async (
    xmlText: string,
    singleStaff: boolean,
    handOverride: Hand,
    profile: HandSpanProfile,
    ignoreAnchors: boolean,
  ) => {
    const store = useStudioStore.getState();
    store.setErrorMsg(null);
    try {
      const nextDoc = parseMusicXml(
        xmlText,
        singleStaff ? { singleStaffHandOverride: handOverride } : undefined,
      );
      await solveAndRender(
        nextDoc,
        xmlText,
        store.fileName,
        store.exportFormat,
        store.mxlContainer,
        profile,
        ignoreAnchors,
      );
    } catch (err) {
      if (err instanceof SolverCancelledError) {
        return;
      }
      store.setErrorMsg(err instanceof Error ? err.message : String(err));
      store.setStatus("错误");
    }
  };

  const handleSingleStaffHandToggle = async (nextHand: Hand) => {
    if (!rawXmlText || !isSingleStaff || nextHand === singleStaffHand) return;
    useStudioStore.getState().setSingleStaffHand(nextHand);
    await reSolveScore(
      rawXmlText,
      isSingleStaff,
      nextHand,
      handSpanProfile,
      ignoreExistingFingerings,
    );
  };

  const handleProfileChange = (nextProfile: HandSpanProfile) => {
    useStudioStore.getState().setHandSpanProfile(nextProfile);
    if (rawXmlText) {
      void reSolveScore(
        rawXmlText,
        isSingleStaff,
        singleStaffHand,
        nextProfile,
        ignoreExistingFingerings,
      );
    }
  };

  const handleIgnoreExistingToggle = (nextIgnore: boolean) => {
    useStudioStore.getState().setIgnoreExistingFingerings(nextIgnore);
    if (rawXmlText) {
      void reSolveScore(
        rawXmlText,
        isSingleStaff,
        singleStaffHand,
        handSpanProfile,
        nextIgnore,
      );
    }
  };

  const handlePriorModeChange = (nextMode: PriorMode) => {
    useStudioStore.getState().setPriorMode(nextMode);
    const request = ++modelRequest.current;
    setPriorLoading(false);
    setPriorFallbackReason(null);
    setPriorProgress(null);
    if (!rawXmlText && solverClientRef.current?.preloadPrior) {
      setPriorLoading(true);
      void solverClientRef.current
        .preloadPrior({
          priorMode: nextMode,
          customModelBaseUrl: useStudioStore.getState().customModelBaseUrl || undefined,
          onProgress: (prog) => {
            if (request === modelRequest.current) setPriorProgress(prog);
          },
        })
        .catch((err) => {
          if (!(err instanceof SolverCancelledError) && request === modelRequest.current) {
            setPriorFallbackReason(err instanceof Error ? err.message : String(err));
          }
        })
        .finally(() => {
          if (request === modelRequest.current) setPriorLoading(false);
        });
      return;
    }
    if (rawXmlText) {
      void reSolveScore(
        rawXmlText,
        isSingleStaff,
        singleStaffHand,
        handSpanProfile,
        ignoreExistingFingerings,
      );
    }
  };

  const handlePriorLambdaChange = (nextLambda: number) => {
    useStudioStore.getState().setPriorLambda(nextLambda);
    if (rawXmlText) {
      void reSolveScore(
        rawXmlText,
        isSingleStaff,
        singleStaffHand,
        handSpanProfile,
        ignoreExistingFingerings,
      );
    }
  };

  const handleCustomModelBaseUrlChange = (nextUrl: string) => {
    useStudioStore.getState().setCustomModelBaseUrl(nextUrl);
    if (rawXmlText && useStudioStore.getState().priorMode === "model-assist") {
      void reSolveScore(
        rawXmlText,
        isSingleStaff,
        singleStaffHand,
        handSpanProfile,
        ignoreExistingFingerings,
      );
    }
  };

  const runLocalAnchorUpdate = async (
    noteUid: string,
    override: AnchorOverride | null,
  ) => {
    const store = useStudioStore.getState();
    if (!store.scoreDoc || !solverClientRef.current) return;
    const targetNote = store.scoreDoc.noteEvents.find((n) => n.noteUid === noteUid);
    if (!targetNote || targetNote.isTieStop) return;

    const { anchors: nextAnchors, removedRawAnchorUids: nextRemoved } = computeNextAnchorState(
      store.anchors,
      store.removedRawAnchorUids,
      targetNote,
      override,
    );

    setIsResolving(true);
    try {
      const isModelAssist = true;
      const input = {
        onsetSlices: store.scoreDoc.onsetSlices,
        profile: store.handSpanProfile,
        priorFingerByNoteUid: store.fingerByNoteUid,
        priorReleases: store.solveResult?.earlyReleasesByNoteUid,
        targetNoteUid: noteUid,
        override,
        anchors: nextAnchors,
        removedRawAnchorUids: nextRemoved,
        ignoreExistingFingerings: store.ignoreExistingFingerings,
        ...(isModelAssist
          ? {
              priorMode: store.priorMode,
              lambda: store.priorLambda,
              ...(store.customModelBaseUrl
                ? { customModelBaseUrl: store.customModelBaseUrl }
                : {}),
            }
          : {}),
      };
      const result = solverClientRef.current.resolveLocal
        ? await solverClientRef.current.resolveLocal(input)
        : localResolveFingering(input);

      if (isModelAssist) setPriorFallbackReason(result.priorFallbackReason ?? null);
      useStudioStore.getState().commitAnchorResolution({
        targetNoteUid: noteUid,
        override,
        result,
      });
    } catch (err) {
      if (!(err instanceof SolverCancelledError)) {
        useStudioStore.getState().setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setIsResolving(false);
    }
  };

  const handleSetAnchor = (noteUid: string, finger: Finger, mode: AnchorOverrideMode) => {
    void runLocalAnchorUpdate(noteUid, { finger, mode });
  };

  const handleRemoveAnchor = (noteUid: string) => {
    void runLocalAnchorUpdate(noteUid, null);
  };

  const onsetSlices = scoreDoc?.onsetSlices ?? [];
  const noteEvents = scoreDoc?.noteEvents ?? [];
  const measureCount = scoreDoc?.measureCount ?? 0;

  const measureRisks = useMemo(
    () => buildMeasureRiskSummaries(measureCount, onsetSlices, solveResult?.warnings ?? []),
    [measureCount, onsetSlices, solveResult],
  );

  const anchoredNotes = useMemo<AnchorMarkerInfo[]>(() => {
    const repairedSet = new Set(solveResult?.repairedAnchorUids ?? []);
    const removedSet = new Set(removedRawAnchorUids);
    const markers: AnchorMarkerInfo[] = [];
    for (const ev of noteEvents) {
      if (ev.isTieStop) continue;
      const userAnc = anchors[ev.noteUid];
      if (userAnc) {
        markers.push({
          noteUid: ev.noteUid,
          measureIndex: ev.measureIndex,
          midi: ev.midi,
          staff: ev.staff,
          onsetTick: ev.onsetTick,
          hand: ev.hand,
          finger: userAnc.finger,
          isConflict: repairedSet.has(ev.noteUid),
        });
        continue;
      }
      if (ev.anchorFinger === undefined) continue;
      if (removedSet.has(ev.noteUid)) continue;
      if (ignoreExistingFingerings && ev.anchorRawPreserved) continue;
      markers.push({
        noteUid: ev.noteUid,
        measureIndex: ev.measureIndex,
        midi: ev.midi,
        staff: ev.staff,
        onsetTick: ev.onsetTick,
        hand: ev.hand,
        finger: ev.anchorFinger,
        isConflict: repairedSet.has(ev.noteUid),
      });
    }
    return markers;
  }, [noteEvents, solveResult, anchors, removedRawAnchorUids, ignoreExistingFingerings]);

  const sortedWarnings = useMemo(
    () => sortWarningsForNavigation(solveResult?.warnings ?? [], onsetSlices),
    [solveResult?.warnings, onsetSlices],
  );

  const selectedNote = useMemo(() => {
    if (!selectedNoteUid) return null;
    return noteEvents.find((n) => n.noteUid === selectedNoteUid) ?? null;
  }, [selectedNoteUid, noteEvents]);

  const visibleRepairSuggestions = useMemo(
    () =>
      (solveResult?.repairSuggestions ?? []).filter(
        (s) => !dismissedRepairIds.has(s.repairId),
      ),
    [solveResult?.repairSuggestions, dismissedRepairIds],
  );

  const hasHighRiskRepair = useMemo(
    () =>
      visibleRepairSuggestions.some(
        (s) => s.issueKind === "chord-over-octave" || s.issueKind === "held-over-octave",
      ),
    [visibleRepairSuggestions],
  );

  useEffect(() => {
    if (visibleRepairSuggestions.length === 0) {
      setRepairPanelOpen(false);
    }
  }, [visibleRepairSuggestions.length]);

  const handleLocateRepairSuggestion = (suggestion: ScoreRepairSuggestion) => {
    useStudioStore.getState().selectSlice(suggestion.sliceId);
    closePopover();
  };

  const handleDismissRepair = (repairId: string) => {
    setDismissedRepairIds((prev) => {
      const next = new Set(prev);
      next.add(repairId);
      return next;
    });
  };

  const commitRepairedScore = async (
    nextRawXml: string,
    nextDoc: ScoreDocument,
    repairSummary: string,
    expectedRunId?: number,
    expectedStartRawXml?: string,
  ) => {
    const store = useStudioStore.getState();
    if (!solverClientRef.current || !store.scoreDoc) return;
    if (expectedRunId !== undefined && expectedRunId !== repairRunIdRef.current) return;
    if (expectedStartRawXml !== undefined && store.rawXmlText !== expectedStartRawXml) return;

    const remapped = remapAnchorState(store.scoreDoc, nextDoc, store);
    const nextResult = await solveScore(
      nextDoc,
      store.handSpanProfile,
      store.ignoreExistingFingerings,
      remapped,
    );
    const latest = useStudioStore.getState();
    if (expectedRunId !== undefined && expectedRunId !== repairRunIdRef.current) return;
    if (expectedStartRawXml !== undefined && latest.rawXmlText !== expectedStartRawXml) return;

    latest.applyScoreRepair({
      rawXmlText: nextRawXml,
      scoreDoc: nextDoc,
      solveResult: nextResult,
      ...remapped,
      repairSummary,
    });
  };

  const handleCancelRepair = () => {
    repairRunIdRef.current += 1;
    repairAbortRef.current?.abort();
    repairAbortRef.current = null;
    setRepairProgress(null);
    setIsApplyingRepair(false);
  };

  const handleApplyRepairOption = async (
    suggestion: ScoreRepairSuggestion,
    option: ScoreRepairOption,
  ) => {
    const store = useStudioStore.getState();
    if (!store.rawXmlText || !store.scoreDoc || !solverClientRef.current) return;

    repairAbortRef.current?.abort();
    repairAbortRef.current = null;
    const runId = ++repairRunIdRef.current;
    const startRawXml = store.rawXmlText;

    playbackEngineRef.current?.stop();
    setRepairProgress(null);
    setIsApplyingRepair(true);
    try {
      const nextRawXml = applyScoreRepairToXml(startRawXml, store.scoreDoc, option);
      if (nextRawXml === startRawXml) return;
      const nextDoc = parseMusicXml(
        nextRawXml,
        store.isSingleStaff ? { singleStaffHandOverride: store.singleStaffHand } : undefined,
      );
      await commitRepairedScore(nextRawXml, nextDoc, suggestion.summary, runId, startRawXml);
    } catch (err) {
      if (!(err instanceof SolverCancelledError) && runId === repairRunIdRef.current) {
        store.setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (runId === repairRunIdRef.current) {
        setIsApplyingRepair(false);
      }
    }
  };

  const runBatchRepairs = async (
    items: BatchScoreRepairSelection[],
    mode: ScoreRepairBatchMode,
  ) => {
    const store = useStudioStore.getState();
    if (!store.rawXmlText || !store.scoreDoc || !solverClientRef.current || items.length === 0) {
      return;
    }

    repairAbortRef.current?.abort();
    const abortController = new AbortController();
    repairAbortRef.current = abortController;
    const runId = ++repairRunIdRef.current;

    const startRawXml = store.rawXmlText;
    const startScoreDoc = store.scoreDoc;
    const startProfile = store.handSpanProfile;
    const startIsSingleStaff = store.isSingleStaff;
    const startSingleStaffHand = store.singleStaffHand;

    playbackEngineRef.current?.stop();
    setIsApplyingRepair(true);
    setRepairProgress({ mode, appliedCount: 0, remainingCount: items.length });
    try {
      const result = await applyAllScoreRepairsStepped({
        rawXmlText: startRawXml,
        scoreDoc: startScoreDoc,
        selections: items,
        profile: startProfile,
        mode,
        dismissedRepairIds,
        allInitialSuggestions: store.solveResult?.repairSuggestions,
        signal: abortController.signal,
        onProgress: (prog) => {
          if (runId === repairRunIdRef.current && !abortController.signal.aborted) {
            setRepairProgress(prog);
          }
        },
      });

      const latest = useStudioStore.getState();
      if (
        result.cancelled ||
        abortController.signal.aborted ||
        runId !== repairRunIdRef.current ||
        latest.rawXmlText !== startRawXml ||
        latest.scoreDoc !== startScoreDoc ||
        latest.handSpanProfile !== startProfile ||
        latest.isSingleStaff !== startIsSingleStaff ||
        latest.singleStaffHand !== startSingleStaffHand
      ) {
        return;
      }

      if (result.appliedCount > 0) {
        const label =
          mode === "force-cascade"
            ? `强制连锁修复 ${result.appliedCount} 处`
            : `一键修复 ${result.appliedCount} 处`;
        await commitRepairedScore(result.rawXmlText, result.scoreDoc, label, runId, startRawXml);
      }
    } catch (err) {
      if (
        !(err instanceof SolverCancelledError) &&
        !abortController.signal.aborted &&
        runId === repairRunIdRef.current
      ) {
        useStudioStore.getState().setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (runId === repairRunIdRef.current) {
        repairAbortRef.current = null;
        setRepairProgress(null);
        setIsApplyingRepair(false);
      }
    }
  };

  const handleApplyAllRepairs = async (items: BatchScoreRepairSelection[]) => {
    await runBatchRepairs(items, "safe");
  };

  const handleForceCascadeRepairs = async (items: BatchScoreRepairSelection[]) => {
    await runBatchRepairs(items, "force-cascade");
  };

  const handleSelectWarning = (cue: TransitionCue) => {
    useStudioStore.getState().selectWarning(cue);
    closePopover();
  };

  return {
    solverClientRef,
    isResolving,
    priorLoading,
    priorProgress,
    priorFallbackReason,
    repairPanelOpen,
    setRepairPanelOpen,
    isApplyingRepair,
    repairProgress,
    visibleRepairSuggestions,
    hasHighRiskRepair,
    onsetSlices,
    noteEvents,
    measureCount,
    measureRisks,
    anchoredNotes,
    sortedWarnings,
    selectedNote,
    solveScore,
    handleSingleStaffHandToggle,
    handleProfileChange,
    handleIgnoreExistingToggle,
    handlePriorModeChange,
    handlePriorLambdaChange,
    handleCustomModelBaseUrlChange,
    handleSetAnchor,
    handleRemoveAnchor,
    handleLocateRepairSuggestion,
    handleDismissRepair,
    handleApplyRepairOption,
    handleApplyAllRepairs,
    handleForceCascadeRepairs,
    handleCancelRepair,
    handleSelectWarning,
  };
}
