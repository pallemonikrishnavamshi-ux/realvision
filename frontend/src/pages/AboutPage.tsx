import { ShieldAlert } from 'lucide-react';
import { TruePixelLogo } from '../components/Logo';

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-6 sm:px-6">
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex items-center gap-3">
          <TruePixelLogo size={32} />
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
              TRUEPIXEL
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Explainable AI for Image &amp; Video Authenticity Analysis · Team Null Pointer
            </p>
          </div>
        </div>
        <p className="mt-4 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          TRUEPIXEL combines specialized deep learning detectors with classical digital image forensics
          and gradient-based explainability to answer four core questions: <strong>What</strong> looks suspicious,{' '}
          <strong>Where</strong> the model focused, <strong>When</strong> anomalies appear in sampled video frames,
          and <strong>Why</strong> supporting evidence agrees or disagrees.
        </p>
      </section>

      <section className="grid gap-4 sm:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Implemented Detection Pipeline</h3>
          <ul className="mt-2.5 space-y-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            <li><strong className="text-slate-800 dark:text-slate-200">AI-Generated Detection:</strong> CommunityForensics ViT-Small (21.8M params, trained across 4,803 generators, MIT).</li>
            <li><strong className="text-slate-800 dark:text-slate-200">Facial Deepfake Detection:</strong> EfficientNet-B4 (17.7M params, FaceForensics++ / StyleGAN2 / 140k faces, MIT), gated by face detection.</li>
            <li><strong className="text-slate-800 dark:text-slate-200">Explainability:</strong> ViT gradient-weighted patch attribution and classic CNN Grad-CAM (<code className="text-[11px]">conv_head</code>).</li>
            <li><strong className="text-slate-800 dark:text-slate-200">Digital Forensics:</strong> Error Level Analysis (JPEG Q=90), 2D FFT spectrum, privacy-safe EXIF parsing, and local noise-residual mapping.</li>
            <li><strong className="text-slate-800 dark:text-slate-200">Video Analysis:</strong> OpenCV frame sampling, per-frame scoring, interval aggregation, clickable seekable timeline.</li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Explicitly Excluded &amp; Out of Scope</h3>
          <ul className="mt-2.5 space-y-2 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
            <li>• External social media / YouTube / URL downloading.</li>
            <li>• Live webcam or real-time streaming detection.</li>
            <li>• Audio deepfake detection.</li>
            <li>• Unverified AI generator attribution (e.g., naming a specific generator).</li>
            <li>• Dedicated pixel-level neural splicing classifier (general splicing cues rely on traditional ELA, FFT, and noise statistics).</li>
            <li>• Training models from the frontend interface.</li>
          </ul>
        </div>
      </section>

      <section className="rounded-xl border border-amber-200 bg-amber-50/60 p-5 dark:border-amber-900/50 dark:bg-amber-950/20">
        <div className="flex items-start gap-2.5">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div className="space-y-1.5 text-xs leading-relaxed text-amber-900/90 dark:text-amber-200/90">
            <h3 className="font-semibold">Responsible Interpretation Notice</h3>
            <p>
              Model scores are probabilistic indicators, not conclusive proof of authenticity or forgery.
              Missing EXIF metadata never proves manipulation; Grad-CAM heatmaps only show regions influencing
              the neural network; and sampled video timelines do not guarantee unsampled intermediate frames are authentic.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
