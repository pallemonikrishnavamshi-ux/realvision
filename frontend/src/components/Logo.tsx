export function TruePixelLogo({ size = 24 }: { size?: number }) {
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
      <rect x="6" y="6" width="5" height="5" rx="1" fill="#FFFFFF" />
      <rect x="13" y="6" width="5" height="5" rx="1" fill="#FFFFFF" fillOpacity="0.45" />
      <rect x="6" y="13" width="5" height="5" rx="1" fill="#FFFFFF" fillOpacity="0.45" />
      <rect x="13" y="13" width="5" height="5" rx="1" fill="#FFFFFF" />
    </svg>
  );
}
