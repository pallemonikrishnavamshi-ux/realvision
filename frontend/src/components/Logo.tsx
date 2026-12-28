/**
 * Minimal geometric REALVISION brand mark (optical aperture + verification diamond).
 */
export function RealVisionLogo({ size = 24 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className="shrink-0"
    >
      <rect width="24" height="24" rx="6" fill="#4F46E5" />
      <path
        d="M4.5 12C6.4 8.6 9 7 12 7C15 7 17.6 8.6 19.5 12C17.6 15.4 15 17 12 17C9 17 6.4 15.4 4.5 12Z"
        stroke="#FFFFFF"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      <circle cx="12" cy="12" r="2.7" fill="#FFFFFF" />
      <circle cx="12" cy="12" r="1.1" fill="#4F46E5" />
    </svg>
  );
}

/** Backward-compatible export alias. */
export const TruePixelLogo = RealVisionLogo;
