"""Static scan of frontend/src/**/*.{ts,tsx} to ensure no React hook is called after an early return."""
import re
from pathlib import Path

SRC = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL\frontend\src")
HOOK_RE = re.compile(r"\b(useState|useEffect|useMemo|useCallback|useRef|useContext|useReducer)\s*\(")

issues = []
for f in sorted(SRC.rglob("*.tsx")):
    text = f.read_text(encoding="utf-8")
    lines = text.splitlines()
    # Simple check inside top-level exported component function
    in_component = False
    brace_depth = 0
    saw_top_return = False
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if re.match(r"^(export\s+)?function\s+[A-Z]\w*\s*\(", stripped):
            in_component = True
            brace_depth = 0
            saw_top_return = False
        if in_component:
            if brace_depth == 1 and re.match(r"^if\s*\(.*\)\s*(\{?\s*return\b)?", stripped):
                # Track multi-line if returning JSX later
                window = "\n".join(lines[idx - 1 : min(len(lines), idx + 4)])
                if "return (" in window or "return <" in window or "return null" in window:
                    saw_top_return = True
            if brace_depth == 1 and stripped.startswith("return "):
                saw_top_return = True
            if saw_top_return and brace_depth == 1 and HOOK_RE.search(stripped):
                issues.append((str(f.relative_to(SRC)), idx, stripped))
            brace_depth += line.count("{") - line.count("}")
            if brace_depth <= 0 and "}" in line:
                in_component = False

if issues:
    print("HOOK ISSUES FOUND:")
    for path, ln, code in issues:
        print(f"  {path}:{ln} -> {code}")
    raise SystemExit(1)
print("OK: Zero React hooks called after conditional returns in frontend/src/**/*.tsx")
