import { useEffect, useId, useMemo, useRef, useState } from "react";
import type { Hand, HandUlnarProfile } from "../domain/types";
import { midiToPitchLabel } from "../solver/keyboard";
import {
  CALIBRATION_ANCHORS,
  buildCalibratedHandUlnarProfile,
  evaluateAlternationBurst,
  evaluateAnchoredSpanAttempt,
  type AlternationStrikeEvent,
  type CalibrationPair,
  type HandCalibrationMeasurements,
} from "../solver/ulnarCalibration";

export interface UlnarCalibrationModalProps {
  open: boolean;
  /** Currently depressed MIDI keys from Web MIDI / virtual keyboard. */
  pressedMidis: ReadonlySet<number>;
  midiConnected: boolean;
  initialProfiles?: {
    LH?: HandUlnarProfile;
    RH?: HandUlnarProfile;
  };
  onApplyCalibration: (profiles: { LH: HandUlnarProfile; RH: HandUlnarProfile }) => void;
  onClose: () => void;
}

type CalibrationStage = "span" | "alternation";

const CALIBRATION_STEPS: Array<{ hand: Hand; pair: CalibrationPair; stage: CalibrationStage }> = [
  { hand: "RH", pair: "3-4", stage: "span" },
  { hand: "RH", pair: "3-4", stage: "alternation" },
  { hand: "RH", pair: "4-5", stage: "span" },
  { hand: "LH", pair: "3-4", stage: "span" },
  { hand: "LH", pair: "3-4", stage: "alternation" },
  { hand: "LH", pair: "4-5", stage: "span" },
];

function getProbeButtonsForStep(hand: Hand, pair: CalibrationPair): number[] {
  const spec = CALIBRATION_ANCHORS[hand][pair];
  const step = hand === "RH" ? 1 : -1;
  const out: number[] = [];
  for (let delta = 1; delta <= 6; delta++) {
    out.push(spec.baseAnchorMidi + step * delta);
  }
  return out;
}

/**
 * Interactive 30-second two-finger anchored MIDI calibration modal.
 * Uses native `<dialog>` (`showModal()`) with `overscroll-behavior: contain`,
 * anti-wrist-twist anchor hold detection, LH/RH mirror instructions, and a 3-second
 * natural alternation burst test (with clickable fallback keys when no MIDI device is attached).
 */
export function UlnarCalibrationModal({
  open,
  pressedMidis,
  midiConnected,
  initialProfiles,
  onApplyCalibration,
  onClose,
}: UlnarCalibrationModalProps) {
  const titleId = useId();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const pressedOutsideRef = useRef(false);

  const [stepIdx, setStepIdx] = useState(0);
  const [measurements, setMeasurements] = useState<Record<Hand, HandCalibrationMeasurements>>({
    RH: {},
    LH: {},
  });
  const [feedback, setFeedback] = useState<{ kind: "info" | "warn" | "ok"; text: string } | null>(
    null
  );
  const [virtualHeldMidis, setVirtualHeldMidis] = useState<Set<number>>(() => new Set());
  const [burstEvents, setBurstEvents] = useState<AlternationStrikeEvent[]>([]);
  const [burstRunning, setBurstRunning] = useState(false);

  const prevPressedRef = useRef<ReadonlySet<number>>(new Set());

  const currentStep = CALIBRATION_STEPS[stepIdx];
  const currentSpec = CALIBRATION_ANCHORS[currentStep.hand][currentStep.pair];

  const combinedHeld = useMemo(() => {
    const merged = new Set<number>(pressedMidis);
    for (const m of virtualHeldMidis) merged.add(m);
    return merged;
  }, [pressedMidis, virtualHeldMidis]);

  // Reset modal flow whenever opened
  useEffect(() => {
    if (!open) return;
    setStepIdx(0);
    setMeasurements({ RH: {}, LH: {} });
    setFeedback(null);
    setVirtualHeldMidis(new Set());
    setBurstEvents([]);
    setBurstRunning(false);
    prevPressedRef.current = new Set(pressedMidis);
  }, [open]);

  // Manage native <dialog> top-layer modal open/close cleanly
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open) {
      if (!dialog.open) {
        if (typeof dialog.showModal === "function") {
          dialog.showModal();
        } else {
          dialog.setAttribute("open", "");
        }
      }
    } else if (dialog.open) {
      if (typeof dialog.close === "function") {
        dialog.close();
      } else {
        dialog.removeAttribute("open");
      }
      dialog.returnValue = "";
    }
  }, [open]);

  // Listen to new MIDI NoteOn / anchor NoteOff transitions while open
  useEffect(() => {
    if (!open) return;
    const prev = prevPressedRef.current;
    const newlyPressed: number[] = [];
    const newlyReleased: number[] = [];

    for (const m of pressedMidis) {
      if (!prev.has(m)) newlyPressed.push(m);
    }
    for (const m of prev) {
      if (!pressedMidis.has(m)) newlyReleased.push(m);
    }
    prevPressedRef.current = new Set(pressedMidis);

    if (currentStep.stage === "span") {
      if (
        newlyReleased.includes(currentSpec.thumbAnchorMidi) &&
        pressedMidis.has(currentSpec.baseAnchorMidi)
      ) {
        setFeedback({
          kind: "warn",
          text: `检测到 1 指（${midiToPitchLabel(currentSpec.thumbAnchorMidi)}）提前松开，请保持 1 指与 ${currentSpec.baseFinger} 指同时贴键防止手腕侧拧借力。`,
        });
      }

      for (const midi of newlyPressed) {
        if (midi === currentSpec.thumbAnchorMidi || midi === currentSpec.baseAnchorMidi) {
          continue;
        }
        recordSpanProbe(midi, combinedHeld);
      }
    } else if (currentStep.stage === "alternation" && newlyPressed.length > 0) {
      const now = Date.now();
      setBurstRunning(true);
      setBurstEvents((prevEvents) => {
        const next = [
          ...prevEvents,
          ...newlyPressed.map((midi) => ({ midi, timeMs: now })),
        ];
        updateBurstSummary(next);
        return next;
      });
    }
  }, [pressedMidis, open, stepIdx]);

  const recordSpanProbe = (probeMidi: number, heldSet: ReadonlySet<number>) => {
    const res = evaluateAnchoredSpanAttempt(
      currentStep.hand,
      currentStep.pair,
      heldSet,
      probeMidi
    );
    if (!res.valid || res.whiteKeySpan === undefined) {
      setFeedback({ kind: "warn", text: res.reason ?? "请保持双指基准键并向正确方向探键" });
      return;
    }

    const span = res.whiteKeySpan;
    const isBlack = Boolean(res.isBlackProbe);
    setMeasurements((prev) => {
      const handM = { ...prev[currentStep.hand] };
      if (currentStep.pair === "3-4") {
        if (isBlack) {
          handM.blackSpan34 = Math.max(handM.blackSpan34 ?? 0, span);
        } else {
          handM.whiteSpan34 = Math.max(handM.whiteSpan34 ?? 0, span);
        }
      } else {
        if (isBlack) {
          handM.blackSpan45 = Math.max(handM.blackSpan45 ?? 0, span);
        } else {
          handM.whiteSpan45 = Math.max(handM.whiteSpan45 ?? 0, span);
        }
      }
      return { ...prev, [currentStep.hand]: handM };
    });

    setFeedback({
      kind: "ok",
      text: `已记录 ${midiToPitchLabel(probeMidi)}（${isBlack ? "黑键" : "白键"}，跨度 ${span.toFixed(2)} 白键）`,
    });
  };

  const updateBurstSummary = (events: AlternationStrikeEvent[]) => {
    const summary = evaluateAlternationBurst(
      events,
      currentSpec.altPitchA,
      currentSpec.altPitchB
    );
    if (summary.measuredAltHz > 0) {
      setMeasurements((prev) => {
        const handM = { ...prev[currentStep.hand] };
        if (currentStep.pair === "3-4") handM.altHz34 = summary.measuredAltHz;
        else handM.altHz45 = summary.measuredAltHz;
        return { ...prev, [currentStep.hand]: handM };
      });
      setFeedback({
        kind: "ok",
        text: `已测得舒适交替速率 ${summary.measuredAltHz.toFixed(1)} 次/秒（有效交替 ${summary.validAlternations} 次，连带误触 ${(summary.adjacentMisstrikeRate * 100).toFixed(0)}%）`,
      });
    }
  };

  const handleVirtualStrike = (midi: number) => {
    if (currentStep.stage === "span") {
      // Automatically engage both anchors if the user clicks a virtual fallback probe without MIDI
      const simulatedHeld = new Set(combinedHeld);
      simulatedHeld.add(currentSpec.thumbAnchorMidi);
      simulatedHeld.add(currentSpec.baseAnchorMidi);
      setVirtualHeldMidis(simulatedHeld);
      recordSpanProbe(midi, simulatedHeld);
    } else {
      const now = Date.now();
      setBurstRunning(true);
      setBurstEvents((prev) => {
        const next = [...prev, { midi, timeMs: now }];
        updateBurstSummary(next);
        return next;
      });
    }
  };

  const handleGoStep = (nextIdx: number) => {
    setStepIdx(Math.max(0, Math.min(CALIBRATION_STEPS.length - 1, nextIdx)));
    setFeedback(null);
    setBurstEvents([]);
    setBurstRunning(false);
    setVirtualHeldMidis(new Set());
  };

  const previewRH = useMemo(
    () =>
      buildCalibratedHandUlnarProfile(measurements.RH, {
        flex34: initialProfiles?.RH?.flex34 ?? 0.5,
        flex45: initialProfiles?.RH?.flex45 ?? 0.6,
      }),
    [measurements.RH, initialProfiles?.RH]
  );

  const previewLH = useMemo(
    () =>
      buildCalibratedHandUlnarProfile(measurements.LH, {
        flex34: initialProfiles?.LH?.flex34 ?? 0.5,
        flex45: initialProfiles?.LH?.flex45 ?? 0.6,
      }),
    [measurements.LH, initialProfiles?.LH]
  );

  const handleApply = () => {
    onApplyCalibration({ LH: previewLH, RH: previewRH });
    onClose();
  };

  const handleDialogClose = () => {
    if (dialogRef.current) {
      dialogRef.current.returnValue = "";
    }
    if (open) onClose();
  };

  const isOutsideDialog = (e: React.PointerEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    if (!dialog) return false;
    const rect = dialog.getBoundingClientRect();
    return (
      e.clientX < rect.left ||
      e.clientX > rect.right ||
      e.clientY < rect.top ||
      e.clientY > rect.bottom
    );
  };

  const thumbHeld = combinedHeld.has(currentSpec.thumbAnchorMidi);
  const baseHeld = combinedHeld.has(currentSpec.baseAnchorMidi);
  const probeButtons = getProbeButtonsForStep(currentStep.hand, currentStep.pair);

  return (
    <dialog
      ref={dialogRef}
      data-testid="ulnar-calibration-dialog"
      aria-labelledby={titleId}
      onClose={handleDialogClose}
      onPointerDown={(e) => {
        pressedOutsideRef.current = isOutsideDialog(e);
      }}
      onPointerUp={(e) => {
        if (pressedOutsideRef.current && isOutsideDialog(e)) {
          onClose();
        }
        pressedOutsideRef.current = false;
      }}
      className="m-auto w-[min(94vw,540px)] max-h-[88vh] overflow-y-auto rounded-2xl border border-slate-200 bg-white p-0 text-slate-900 shadow-2xl backdrop:bg-slate-900/45 backdrop:backdrop-blur-[2px]"
    >
      <div className="flex items-start justify-between gap-3 border-b border-slate-100 px-5 py-4">
        <div>
          <h1 id={titleId} className="text-base font-semibold text-slate-900">
            30 秒尺侧指蹼与独立度实测标定
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            {midiConnected
              ? "已连接 MIDI 键盘：请直接按真实琴键测量，系统自动锁定 1 指防手腕侧拧代偿。"
              : "未检测到 MIDI 键盘：可用下方模拟琴键按实际轻松触及的键位完成标定。"}
          </p>
        </div>
        <button
          type="button"
          data-testid="ulnar-calib-close-btn"
          aria-label="关闭标定弹窗"
          onClick={onClose}
          className="rounded-lg px-2 py-1 text-sm text-slate-400 hover:bg-slate-100 hover:text-slate-700"
        >
          ✕
        </button>
      </div>

      <div className="space-y-4 px-5 py-4">
        {/* Step indicator */}
        <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="标定步骤">
          {CALIBRATION_STEPS.map((st, idx) => {
            const active = idx === stepIdx;
            const handLabel = st.hand === "RH" ? "右" : "左";
            const stageLabel = st.stage === "span" ? "跨度" : "交替";
            return (
              <button
                key={`${st.hand}-${st.pair}-${st.stage}`}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`calib-step-${idx}`}
                onClick={() => handleGoStep(idx)}
                className={`rounded-full px-2.5 py-1 text-[11px] font-medium transition ${
                  active
                    ? "bg-teal-700 text-white"
                    : "border border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100"
                }`}
              >
                {idx + 1}. {handLabel}手 {st.pair} {stageLabel}
              </button>
            );
          })}
        </div>

        {/* Active step instruction card */}
        <div className="space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-3.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold text-slate-900">
              {currentStep.hand === "RH" ? "右手" : "左手"} · {currentStep.pair} 指
              {currentStep.stage === "span" ? "双指锚定轻松跨度" : " 3 秒自然交替速度"}
            </span>
            <span className="rounded-full bg-white px-2 py-0.5 text-[11px] font-medium text-teal-800 border border-teal-200">
              步骤 {stepIdx + 1} / {CALIBRATION_STEPS.length}
            </span>
          </div>

          {currentStep.stage === "span" ? (
            <>
              <p className="text-xs leading-relaxed text-slate-700">
                1) 请先用 <strong>1 指</strong>按住{" "}
                <strong>{midiToPitchLabel(currentSpec.thumbAnchorMidi)}</strong>、
                <strong>{currentSpec.baseFinger} 指</strong>按住{" "}
                <strong>{midiToPitchLabel(currentSpec.baseAnchorMidi)}</strong> 并保持不松手；
                <br />
                2) 保持手腕自然平直，用 <strong>{currentSpec.probeFinger} 指</strong>向
                <strong>{currentSpec.directionLabel}</strong>轻触你能<strong>无拉扯</strong>够到的最远白键（可再测一次黑键）。
              </p>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span
                  data-testid="anchor-thumb-status"
                  className={`rounded-md border px-2 py-1 font-medium ${
                    thumbHeld
                      ? "border-emerald-300 bg-emerald-50 text-emerald-800"
                      : "border-slate-200 bg-white text-slate-500"
                  }`}
                >
                  1 指锚点 {midiToPitchLabel(currentSpec.thumbAnchorMidi)}：
                  {thumbHeld ? "已贴键" : "待按住"}
                </span>
                <span
                  data-testid="anchor-base-status"
                  className={`rounded-md border px-2 py-1 font-medium ${
                    baseHeld
                      ? "border-emerald-300 bg-emerald-50 text-emerald-800"
                      : "border-slate-200 bg-white text-slate-500"
                  }`}
                >
                  {currentSpec.baseFinger} 指锚点 {midiToPitchLabel(currentSpec.baseAnchorMidi)}：
                  {baseHeld ? "已贴键" : "待按住"}
                </span>
              </div>

              <div className="pt-1">
                <div className="mb-1.5 text-[11px] font-medium text-slate-500">
                  点击模拟探键（自动模拟锚定 1+{currentSpec.baseFinger} 指，或直接在 MIDI 琴上弹奏）：
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {probeButtons.map((midi) => (
                    <button
                      key={midi}
                      type="button"
                      data-testid={`calib-probe-${midi}`}
                      onClick={() => handleVirtualStrike(midi)}
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-semibold text-slate-800 hover:border-teal-600 hover:bg-teal-50"
                    >
                      {midiToPitchLabel(midi)}
                    </button>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <>
              <p className="text-xs leading-relaxed text-slate-700">
                请用 <strong>{currentSpec.baseFinger} 指</strong>（
                {midiToPitchLabel(currentSpec.altPitchA)}）与{" "}
                <strong>{currentSpec.probeFinger} 指</strong>（
                {midiToPitchLabel(currentSpec.altPitchB)}）以<strong>不僵硬、不连带误触</strong>
                的自然速度交替敲击约 3 秒。
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  data-testid={`calib-alt-a-${currentSpec.altPitchA}`}
                  onClick={() => handleVirtualStrike(currentSpec.altPitchA)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:border-teal-600 hover:bg-teal-50"
                >
                  {currentSpec.baseFinger} 指 · {midiToPitchLabel(currentSpec.altPitchA)}
                </button>
                <button
                  type="button"
                  data-testid={`calib-alt-b-${currentSpec.altPitchB}`}
                  onClick={() => handleVirtualStrike(currentSpec.altPitchB)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:border-teal-600 hover:bg-teal-50"
                >
                  {currentSpec.probeFinger} 指 · {midiToPitchLabel(currentSpec.altPitchB)}
                </button>
                {burstRunning && (
                  <button
                    type="button"
                    onClick={() => {
                      setBurstEvents([]);
                      setBurstRunning(false);
                      setFeedback(null);
                    }}
                    className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-500 hover:bg-slate-100"
                  >
                    重测本段
                  </button>
                )}
              </div>
              <div className="text-[11px] text-slate-500">
                已采集击键：{burstEvents.length} 次
              </div>
            </>
          )}

          {feedback && (
            <div
              data-testid="ulnar-calib-feedback"
              role={feedback.kind === "warn" ? "alert" : "status"}
              className={`rounded-lg border px-3 py-2 text-xs ${
                feedback.kind === "warn"
                  ? "border-amber-300 bg-amber-50 text-amber-900"
                  : feedback.kind === "ok"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                    : "border-slate-200 bg-white text-slate-700"
              }`}
            >
              {feedback.text}
            </div>
          )}
        </div>

        {/* Live preview of computed LH/RH profiles */}
        <div
          data-testid="ulnar-calib-preview"
          className="grid grid-cols-2 gap-2.5 rounded-xl border border-slate-200 bg-white p-3 text-xs"
        >
          <div>
            <div className="font-semibold text-teal-800">右手实测画像</div>
            <div className="mt-1 text-slate-700">
              3–4 灵活度：<strong>{previewRH.flex34.toFixed(2)}</strong> · 4–5：
              <strong>{previewRH.flex45.toFixed(2)}</strong>
            </div>
            {previewRH.measuredAltHz34 && (
              <div className="text-[11px] text-slate-500">
                3–4 舒适交替：{previewRH.measuredAltHz34.toFixed(1)} 次/秒
              </div>
            )}
          </div>
          <div>
            <div className="font-semibold text-blue-800">左手实测画像</div>
            <div className="mt-1 text-slate-700">
              3–4 灵活度：<strong>{previewLH.flex34.toFixed(2)}</strong> · 4–5：
              <strong>{previewLH.flex45.toFixed(2)}</strong>
            </div>
            {previewLH.measuredAltHz34 && (
              <div className="text-[11px] text-slate-500">
                3–4 舒适交替：{previewLH.measuredAltHz34.toFixed(1)} 次/秒
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between gap-2 border-t border-slate-100 bg-slate-50/70 px-5 py-3">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={stepIdx === 0}
            onClick={() => handleGoStep(stepIdx - 1)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
          >
            上一步
          </button>
          {stepIdx < CALIBRATION_STEPS.length - 1 && (
            <button
              type="button"
              data-testid="ulnar-calib-next-btn"
              onClick={() => handleGoStep(stepIdx + 1)}
              className="rounded-lg border border-teal-600 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800 hover:bg-teal-100"
            >
              下一步
            </button>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-100"
          >
            取消
          </button>
          <button
            type="button"
            data-testid="ulnar-calib-apply-btn"
            onClick={handleApply}
            className="rounded-lg bg-teal-700 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-teal-800"
          >
            应用标定结果
          </button>
        </div>
      </div>
    </dialog>
  );
}
