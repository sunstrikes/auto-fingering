import type { ChangeEvent } from "react";
import type { Hand, PracticeMode } from "../domain/types";
import type { MidiConnectionState } from "../midi/webMidi";
import type { ExportFormat } from "../musicxml/scoreSession";
import type { SuspendedGuidedSessionSnapshot } from "../store/useGuidedSessionStore";
import { GuidedResumePill } from "./GuidedSessionHeader";
import { formatMidiStatusLabel, getMidiStatusBadgeClass } from "./PracticeSettingsModal";

export interface FreeStudioHeaderProps {
  hasScore: boolean;
  sessionPhase: string;
  suspendedSnapshot: SuspendedGuidedSessionSnapshot | null;
  remainingMinutes: number;
  hasPersistenceStorage: boolean;
  library: string[];
  effectivePracticeMode: PracticeMode;
  isSingleStaff: boolean;
  singleStaffHand: Hand;
  ignoreExistingFingerings: boolean;
  canUndo: boolean;
  canRedo: boolean;
  exportFormat: ExportFormat;
  renderedXml: string | null;
  midiState: MidiConnectionState;
  onResumeSuspendedSession: () => void;
  onEndSession: () => void;
  onEnterGuidedLaunch: () => void;
  onFileChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onOpenBackup: () => void;
  onLibrarySelect: (name: string) => void;
  onChangePracticeMode: (mode: PracticeMode) => void;
  onSingleStaffHandToggle: (hand: Hand) => void;
  onIgnoreExistingToggle: (checked: boolean) => void;
  onUndo: () => void;
  onRedo: () => void;
  onChangeExportFormat: (format: ExportFormat) => void;
  onDownload: () => void;
  onOpenSettings: () => void;
}

export function FreeStudioHeader({
  hasScore,
  sessionPhase,
  suspendedSnapshot,
  remainingMinutes,
  hasPersistenceStorage,
  library,
  effectivePracticeMode,
  isSingleStaff,
  singleStaffHand,
  ignoreExistingFingerings,
  canUndo,
  canRedo,
  exportFormat,
  renderedXml,
  midiState,
  onResumeSuspendedSession,
  onEndSession,
  onEnterGuidedLaunch,
  onFileChange,
  onOpenBackup,
  onLibrarySelect,
  onChangePracticeMode,
  onSingleStaffHandToggle,
  onIgnoreExistingToggle,
  onUndo,
  onRedo,
  onChangeExportFormat,
  onDownload,
  onOpenSettings,
}: FreeStudioHeaderProps) {
  return (
    <header className="shrink-0 border-b border-slate-200 bg-white px-2.5 py-1 sm:px-3.5">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-1.5 xl:flex-nowrap">
        <div className="shrink-0">
          <h1 className="whitespace-nowrap text-sm font-semibold tracking-tight text-slate-900">
            <span className="hidden xl:inline">MusicXML </span>钢琴自动指法
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-1 xl:flex-nowrap xl:gap-1.5">
          {sessionPhase === "suspended" && suspendedSnapshot ? (
            <GuidedResumePill
              remainingMinutes={remainingMinutes}
              queueIndex={suspendedSnapshot.currentQueueIndex}
              queueLength={suspendedSnapshot.chunkQueue.length}
              onResume={onResumeSuspendedSession}
              onEndSession={onEndSession}
            />
          ) : hasScore ? (
            <div
              data-testid="guided-launch-strip"
              className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-teal-200 bg-teal-50/80 p-0.5 text-xs"
            >
              <span
                data-testid="free-studio-mode-label"
                className="hidden rounded bg-white px-1.5 py-0.5 text-[11px] font-medium text-slate-600 shadow-2xs 2xl:inline"
              >
                Free Studio
              </span>
              <button
                type="button"
                data-testid="enter-guided-session-btn"
                onClick={onEnterGuidedLaunch}
                className="shrink-0 whitespace-nowrap rounded-md bg-teal-600 px-2 py-0.5 text-xs font-semibold text-white hover:bg-teal-700"
              >
                科学练琴<span className="hidden 2xl:inline"> (Guided)</span>
              </button>
            </div>
          ) : null}

          <label className="shrink-0 cursor-pointer whitespace-nowrap rounded-lg bg-slate-900 px-2 py-0.5 text-xs font-medium text-white hover:bg-slate-800 xl:px-2.5 xl:py-1">
            上传<span className="hidden 2xl:inline"> .musicxml / .mxl</span>
            <input
              type="file"
              accept=".musicxml,.xml,.mxl"
              className="hidden"
              onChange={onFileChange}
            />
          </label>

          {hasPersistenceStorage && (
            <button
              type="button"
              data-testid="practice-backup-open"
              className="shrink-0 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-0.5 text-xs text-slate-700 hover:bg-slate-50 xl:px-2.5 xl:py-1"
              onClick={onOpenBackup}
            >
              <span className="hidden xl:inline">练习</span>备份
            </button>
          )}

          {library.length > 0 && (
            <select
              aria-label="已上传乐谱"
              className="max-w-[6.5rem] shrink-0 rounded-lg border border-slate-300 bg-white px-1.5 py-0.5 text-xs lg:max-w-[7.5rem] xl:max-w-[10rem] xl:py-1"
              value=""
              onChange={(e) => onLibrarySelect(e.target.value)}
            >
              <option value="">已上传乐谱…</option>
              {library.map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          )}

          <div
            data-testid="practice-mode-selector"
            className="inline-flex shrink-0 rounded-lg border border-slate-300 bg-slate-100 p-0.5 text-xs font-medium"
            role="group"
            aria-label="练习模式"
          >
            {(
              [
                { mode: "both" as const, prefix: "", label: "双手" },
                { mode: "rh-only" as const, prefix: "仅", label: "右手" },
                { mode: "lh-only" as const, prefix: "仅", label: "左手" },
              ] as const
            ).map(({ mode, prefix, label }) => {
              const isActive = effectivePracticeMode === mode;
              const isLockedOut = isSingleStaff && !isActive;
              return (
                <button
                  key={mode}
                  type="button"
                  data-testid={`practice-mode-${mode}`}
                  aria-pressed={isActive}
                  disabled={isLockedOut}
                  onClick={() => onChangePracticeMode(mode)}
                  className={`whitespace-nowrap rounded-md px-1.5 py-0.5 transition xl:px-2 xl:py-1 ${
                    isActive
                      ? "bg-white text-slate-900 shadow-xs"
                      : "text-slate-600 hover:text-slate-900"
                  } disabled:cursor-not-allowed disabled:opacity-40`}
                >
                  {prefix && <span className="hidden lg:inline">{prefix}</span>}
                  {label}
                </button>
              );
            })}
          </div>

          {isSingleStaff && (
            <div
              className="inline-flex shrink-0 rounded-lg border border-slate-300 bg-slate-100 p-0.5 text-xs font-medium"
              role="group"
              aria-label="单谱表声部手别"
            >
              <button
                type="button"
                onClick={() => onSingleStaffHandToggle("RH")}
                className={`whitespace-nowrap rounded-md px-1.5 py-0.5 transition xl:px-2 xl:py-1 ${
                  singleStaffHand === "RH"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                右手
              </button>
              <button
                type="button"
                onClick={() => onSingleStaffHandToggle("LH")}
                className={`whitespace-nowrap rounded-md px-1.5 py-0.5 transition xl:px-2 xl:py-1 ${
                  singleStaffHand === "LH"
                    ? "bg-white text-slate-900 shadow-xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                左手
              </button>
            </div>
          )}

          <label
            title="忽略原谱已有指法"
            className="inline-flex shrink-0 cursor-pointer items-center gap-1 whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-50 xl:gap-1.5 xl:px-2.5 xl:py-1"
          >
            <input
              type="checkbox"
              aria-label="忽略原谱已有指法"
              checked={ignoreExistingFingerings}
              onChange={(e) => onIgnoreExistingToggle(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-slate-900"
            />
            <span>
              忽略原<span className="hidden xl:inline">谱已有</span>指法
            </span>
          </label>

          <div className="inline-flex shrink-0 items-center gap-1">
            <button
              type="button"
              data-testid="undo-btn"
              disabled={!canUndo}
              onClick={onUndo}
              className="whitespace-nowrap rounded-lg border border-slate-300 bg-white px-1.5 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-45 xl:px-2.5 xl:py-1"
            >
              撤销
            </button>
            <button
              type="button"
              data-testid="redo-btn"
              disabled={!canRedo}
              onClick={onRedo}
              className="whitespace-nowrap rounded-lg border border-slate-300 bg-white px-1.5 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-45 xl:px-2.5 xl:py-1"
            >
              重做
            </button>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            <select
              aria-label="导出格式"
              value={exportFormat}
              onChange={(e) => onChangeExportFormat(e.target.value as ExportFormat)}
              disabled={!renderedXml}
              className="rounded-lg border border-slate-300 bg-white px-1.5 py-0.5 text-xs text-slate-700 disabled:cursor-not-allowed disabled:opacity-50 xl:px-2 xl:py-1"
            >
              <option value="musicxml">.musicxml</option>
              <option value="mxl">.mxl</option>
            </select>

            <button
              type="button"
              disabled={!renderedXml}
              title={`下载 .${exportFormat}`}
              onClick={onDownload}
              className="whitespace-nowrap rounded-lg border border-slate-300 bg-white px-2 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-50 xl:px-2.5 xl:py-1"
            >
              下载
            </button>

            <button
              type="button"
              data-testid="header-midi-status-btn"
              title={`${formatMidiStatusLabel(midiState)} · 设置`}
              onClick={onOpenSettings}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border px-2 py-0.5 text-xs font-medium transition hover:opacity-90 xl:px-2.5 xl:py-1 ${getMidiStatusBadgeClass(midiState)}`}
            >
              <span
                aria-hidden="true"
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                  midiState.status === "connected"
                    ? "bg-emerald-500"
                    : midiState.status === "no-devices" || midiState.status === "requesting"
                      ? "bg-amber-500"
                      : midiState.status === "denied" || midiState.status === "error"
                        ? "bg-red-500"
                        : "bg-slate-400"
                }`}
              />
              <span className="hidden xl:inline">{formatMidiStatusLabel(midiState)} · </span>
              <span>设置</span>
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
