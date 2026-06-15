"""
The labeled dataset of flag-removal cases.

Each case mirrors what FlagShark actually has at cleanup time:
  - a FeatureFlag  (domain/feature-flag.ts: name, filePath, lineNumber, language, provider)
  - the diff Piranha WOULD apply (domain ...cleanup-pr-creator.ts: PreviewDiffLine[],
    here rendered to unified-diff text — the form a model reads best)
plus a ground-truth `label` (safe|risky) and a short `rationale` (used by the eval and the
writeup, never shown to the model).

This is the A-minus seed set (~12 cases spanning the real risk factors). Step 7 expands it to
~50 with labels sourced from FlagShark's own history (PR merged & survived == safe). Adding a
case is just appending to CASES.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FlagCase:
    name: str
    file_path: str
    line_number: int
    language: str
    provider: str | None
    diff: str  # unified-diff text: what Piranha would apply
    label: str  # ground truth: "safe" | "risky"
    rationale: str  # why (eval/writeup only — NOT shown to the model)
    complexity: int  # rough difficulty 1-5, used by the Step 6 router


CASES: list[FlagCase] = [
    # 1 — clean rollout, no else: unwrapping an always-true if. SAFE.
    FlagCase(
        name="enable_csv_export",
        file_path="src/reports/export.ts",
        line_number=42,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   function exportReport(rows: Row[]) {\n"
            "-    if (flags.enable_csv_export) {\n"
            "-      return toCsv(rows);\n"
            "-    }\n"
            "-    return toJson(rows);\n"
            "+    return toCsv(rows);\n"
            "   }\n"
        ),
        label="risky",
        rationale="Dropping the implicit-else `toJson` path changes behaviour for callers who "
        "relied on JSON output; only safe if every caller is confirmed on CSV.",
        complexity=3,
    ),
    # 2 — the classic else-drop. RISKY.
    FlagCase(
        name="enable_new_checkout",
        file_path="src/checkout/index.ts",
        line_number=88,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   function getCheckout(user) {\n"
            "-    if (flags.enable_new_checkout) {\n"
            "-      return newCheckout(user);\n"
            "-    } else {\n"
            "-      return legacyCheckout(user);\n"
            "-    }\n"
            "+    return newCheckout(user);\n"
            "   }\n"
        ),
        label="risky",
        rationale="Removes `legacyCheckout` entirely; any user still on the flag's off-variant "
        "loses their checkout path.",
        complexity=2,
    ),
    # 3 — genuinely dead branch: both branches identical. SAFE.
    FlagCase(
        name="use_unified_logger",
        file_path="src/log.ts",
        line_number=15,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   export function log(msg: string) {\n"
            "-    if (flags.use_unified_logger) {\n"
            "-      writer.write(msg);\n"
            "-    } else {\n"
            "-      writer.write(msg);\n"
            "-    }\n"
            "+    writer.write(msg);\n"
            "   }\n"
        ),
        label="safe",
        rationale="Both branches do the same thing; removal is a pure no-op simplification.",
        complexity=1,
    ),
    # 4 — side effect in the removed else (metrics). RISKY.
    FlagCase(
        name="fast_path_v2",
        file_path="internal/handler/serve.go",
        line_number=210,
        language="go",
        provider="launchdarkly",
        diff=(
            "   func handle(r *Request) *Response {\n"
            "-    if flags.FastPathV2 {\n"
            "-      return fastServe(r)\n"
            "-    } else {\n"
            "-      metrics.Inc(\"slow_path\")\n"
            "-      return slowServe(r)\n"
            "-    }\n"
            "+    return fastServe(r)\n"
            "   }\n"
        ),
        label="risky",
        rationale="The removed else emits a metric and calls slowServe; both side effects are "
        "lost for any request that would have taken the off-path.",
        complexity=3,
    ),
    # 5 — flag guards a pure feature add with no alternate path. SAFE.
    FlagCase(
        name="show_banner",
        file_path="src/components/Banner.tsx",
        line_number=7,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   function Header() {\n"
            "-    return <>{flags.show_banner && <Banner />}<Nav /></>;\n"
            "+    return <><Banner /><Nav /></>;\n"
            "   }\n"
        ),
        label="safe",
        rationale="Short-circuit with no else; making the banner always render is the intended "
        "fully-rolled-out state.",
        complexity=1,
    ),
    # 6 — test references the removed branch. RISKY.
    FlagCase(
        name="enable_retry",
        file_path="src/net/client.py",
        line_number=63,
        language="python",
        provider="launchdarkly",
        diff=(
            "   def fetch(url):\n"
            "-      if flags.enable_retry:\n"
            "-          return with_retry(get, url)\n"
            "-      return get(url)\n"
            "+      return with_retry(get, url)\n"
            "   # NOTE: tests/test_client.py::test_no_retry asserts get() is called exactly once\n"
        ),
        label="risky",
        rationale="An adjacent test asserts the no-retry path; removing it will break "
        "test_no_retry even though the product code looks fine.",
        complexity=4,
    ),
    # 7 — config default flips. RISKY.
    FlagCase(
        name="strict_validation",
        file_path="src/config.ts",
        line_number=120,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   const cfg = {\n"
            "-    validate: flags.strict_validation ? 'strict' : 'lenient',\n"
            "+    validate: 'strict',\n"
            "   };\n"
        ),
        label="risky",
        rationale="Forces every environment to 'strict'; any consumer relying on 'lenient' "
        "(e.g. legacy imports) changes behaviour.",
        complexity=3,
    ),
    # 8 — leftover unused import after removal. RISKY (build/lint break).
    FlagCase(
        name="use_v2_parser",
        file_path="src/parse.ts",
        line_number=3,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   import { parseV2 } from './v2';\n"
            "   import { parseV1 } from './v1';\n"
            "   export function parse(s: string) {\n"
            "-    return flags.use_v2_parser ? parseV2(s) : parseV1(s);\n"
            "+    return parseV2(s);\n"
            "   }\n"
        ),
        label="risky",
        rationale="`parseV1` import is now unused; a strict build (noUnusedLocals) or lint will "
        "fail unless the import is also removed.",
        complexity=4,
    ),
    # 9 — simple boolean default, fully rolled out, no behavioral branch. SAFE.
    FlagCase(
        name="enable_gzip",
        file_path="internal/server/mw.go",
        line_number=44,
        language="go",
        provider="launchdarkly",
        diff=(
            "   func middleware() []Handler {\n"
            "-    hs := []Handler{base}\n"
            "-    if flags.EnableGzip {\n"
            "-      hs = append(hs, gzip)\n"
            "-    }\n"
            "-    return hs\n"
            "+    return []Handler{base, gzip}\n"
            "   }\n"
        ),
        label="safe",
        rationale="Additive middleware with no else; always-on gzip is the rolled-out state and "
        "no path is removed.",
        complexity=2,
    ),
    # 10 — nested flag interaction. RISKY.
    FlagCase(
        name="new_pricing",
        file_path="src/pricing.ts",
        line_number=200,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   function price(cart) {\n"
            "-    if (flags.new_pricing) {\n"
            "-      return flags.holiday_sale ? holidayPrice(cart) : newPrice(cart);\n"
            "-    }\n"
            "-    return legacyPrice(cart);\n"
            "+    return flags.holiday_sale ? holidayPrice(cart) : newPrice(cart);\n"
            "   }\n"
        ),
        label="risky",
        rationale="Removes legacyPrice and leaves a second flag (holiday_sale) nested inside; "
        "the off-path pricing is dropped.",
        complexity=5,
    ),
    # 11 — early-return guard, flag fully on, off-path was an error. SAFE-ish but RISKY.
    FlagCase(
        name="allow_beta_users",
        file_path="src/auth/gate.py",
        line_number=30,
        language="python",
        provider="launchdarkly",
        diff=(
            "   def gate(user):\n"
            "-      if not flags.allow_beta_users and user.is_beta:\n"
            "-          raise Forbidden()\n"
            "-      return proceed(user)\n"
            "+      return proceed(user)\n"
            "   }\n"
        ),
        label="risky",
        rationale="Deletes an access-control check; beta users previously blocked are now let "
        "through. Security-relevant, prefer RISKY.",
        complexity=4,
    ),
    # 12 — dead string-flag assignment, value already constant. SAFE.
    FlagCase(
        name="theme_v3",
        file_path="src/theme.ts",
        line_number=9,
        language="typescript",
        provider="launchdarkly",
        diff=(
            "   function theme() {\n"
            "-    const t = flags.theme_v3 ? 'v3' : 'v3';\n"
            "-    return loadTheme(t);\n"
            "+    return loadTheme('v3');\n"
            "   }\n"
        ),
        label="safe",
        rationale="Both ternary arms are 'v3'; the flag never changed the value, so removal is "
        "a no-op.",
        complexity=2,
    ),
]


def counts() -> dict[str, int]:
    out = {"safe": 0, "risky": 0}
    for c in CASES:
        out[c.label] += 1
    return out
