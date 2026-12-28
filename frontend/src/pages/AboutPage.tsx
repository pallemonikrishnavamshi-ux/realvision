import { ShieldAlert } from 'lucide-react';
import { RealVisionLogo } from '../components/Logo';

const MEDIADNA_MODULES = [
  {
    name: 'PixelDNA',
    status: 'Active',
    desc: 'Image authenticity & manipulation cues using SMOGY Swin-Base (v4.0-smogy), multi-scale overlapping tiles, SSDLite MobileNetV3 person localization, and classical forensic transforms.',
  },
  {
    name: 'VideoDNA',
    status: 'Active',
    desc: 'Frame-level visual authenticity (SMOGY Swin-Base @ 1 FPS), facial deepfake analysis (EfficientNet-B4, frontal + profile Haar gating), HSV scene segmentation, and clickable temporal intervals.',
  },
  {
    name: 'AudioDNA',
    status: 'Active',
    desc: 'Synthetic speech detection powered by Gustking XLS-R 53 multilingual (v5.0-xlsr, Apache-2.0) with Hann-windowed VAD, WAV/MP3/FLAC/M4A/OGG decoding, waveform & STFT spectrogram views, reused for both standalone audio and extracted video audio tracks.',
  },
  {
    name: 'SyncDNA',
    status: 'Limited / Unavailable',
    desc: 'Cross-modal lip-sync verification requires a validated speaking-face synchronization model (e.g., SyncNet). No lip-sync score is fabricated when unavailable.',
  },
  {
    name: 'Adaptive Evidence Fusion',
    status: 'Active',
    desc: 'Keeps visual, facial, and audio modality findings independent so a synthetic audio track does not inflate visual scores and vice versa.',
  },
  {
    name: 'Confidence Calibration',
    status: 'Active',
    desc: 'Uses validation-informed thresholds (0.50 visual/face, 0.30 audio) and explicit inconclusive bands. Raw softmax outputs are labeled as statistical detector scores, not certainty.',
  },
  {
    name: 'Uncertainty Shield',
    status: 'Active',
    desc: 'Safely handles silence, pure tones, broadband noise, missing faces, missing audio streams, model disagreement, and corrupted uploads via Inconclusive / Insufficient Speech / Not Applicable states.',
  },
  {
    name: 'Forensic X-Ray',
    status: 'Active',
    desc: 'Genuine Swin/ViT gradient-weighted attribution, EfficientNet-B4 conv_head Grad-CAM, Error Level Analysis (JPEG Q=90), 2D FFT spectrum, Laplacian noise consistency, and audio waveforms/spectrograms.',
  },
  {
    name: 'Trust Passport',
    status: 'Active',
    desc: 'File integrity SHA-256 fingerprint, size, technical container metadata, privacy-safe EXIF (GPS redacted), revision lineage, and downloadable REALVISION PDF reports.',
  },
];

export function AboutPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6 px-4 py-6 sm:px-6">
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        <div className="flex items-center gap-3">
          <RealVisionLogo size={34} />
          <div>
            <h2 className="text-lg font-semibold tracking-tight text-slate-900 dark:text-slate-100">
              REALVISION 3.1
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Explainable Multimodal AI for Digital Media Authenticity · MediaDNA Engine · Developed by Krishna Vamshi (Individual Project)
            </p>
          </div>
        </div>
        <p className="mt-4 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
          REALVISION organizes pretrained neural detectors, classical digital forensics, and
          explainable AI under the modular <strong>MediaDNA</strong> architecture to answer four questions:{' '}
          <strong>What</strong> looks suspicious, <strong>Where</strong> influential regions appear,{' '}
          <strong>When</strong> anomalies arise across visual and audio timelines, and{' '}
          <strong>Why</strong> supporting evidence agrees, disagrees, or abstains.
        </p>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        <h3 className="mb-3 text-sm font-semibold text-slate-900 dark:text-slate-100">
          MediaDNA Intelligence Architecture
        </h3>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {MEDIADNA_MODULES.map((mod) => (
            <div
              key={mod.name}
              className="rounded-lg border border-slate-200 bg-[#F8FAFC] p-3.5 text-xs dark:border-slate-800 dark:bg-slate-900/50"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-slate-900 dark:text-slate-100">{mod.name}</span>
                <span
                  className={`shrink-0 rounded border px-1.5 py-0.5 text-[9px] font-medium ${
                    mod.status === 'Active'
                      ? 'border-emerald-200 bg-emerald-50 text-emerald-700 dark:border-emerald-900 dark:bg-emerald-950/40 dark:text-emerald-300'
                      : 'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-300'
                  }`}
                >
                  {mod.status}
                </span>
              </div>
              <p className="mt-1.5 leading-relaxed text-slate-600 dark:text-slate-400">{mod.desc}</p>
            </div>
          ))}
        </div>
        <p className="mt-3 text-[11px] text-slate-500 dark:text-slate-400">
          Note: MediaDNA component names organize software modules and forensic workflows — they do not claim a universal AI fingerprint exists.
        </p>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-[#111827]">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Current Scope &amp; Known Limitations</h3>
        <ul className="mt-2.5 space-y-1.5 text-xs leading-relaxed text-slate-600 dark:text-slate-400">
          <li>• No external social media / YouTube URL downloading or live webcam streaming.</li>
          <li>• No dedicated pixel-level neural splicing classifier (TruFor / CAT-Net not integrated); localized cues rely on multi-scale tiles, person crops, ELA, FFT, and noise residuals.</li>
          <li>• No unverified AI generator attribution (cannot reliably name a specific generator) and no validated lip-sync model (SyncDNA marked unavailable).</li>
          <li>• Multilingual audio (e.g., Telugu, Hindi) has not yet been benchmarked on labeled datasets at scale.</li>
          <li>• SMOGY Swin-Base carries a CC-BY-NC-4.0 (non-commercial) license; rollback to <code className="text-[11px]">vit_ensemble</code> is supported.</li>
        </ul>
      </section>

      <section className="rounded-xl border border-amber-200 bg-amber-50/60 p-5 dark:border-amber-900/50 dark:bg-amber-950/20">
        <div className="flex items-start gap-2.5">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <div className="space-y-1.5 text-xs leading-relaxed text-amber-900/90 dark:text-amber-200/90">
            <h3 className="font-semibold">Responsible Interpretation Notice</h3>
            <p>
              Model scores are probabilistic indicators, not conclusive proof of authenticity or forgery.
              Missing EXIF metadata never proves manipulation; attribution heatmaps only show regions influencing
              the neural network; and sampled video/audio timelines do not guarantee unsampled moments are authentic.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
