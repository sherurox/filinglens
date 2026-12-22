/** Citation marks inside an answer: "Up 5% [F2]." -> text, tag F2, text (FL-M9 T12). */
export type Part = { text: string } | { tag: string };

export function paragraphs(text: string): Part[][] {
  return text
    .split(/\n\s*\n/)
    .filter((p) => p.trim() !== "")
    .map((p) =>
      p
        .trim()
        .split(/(\[F?\d+\])/)
        .filter((s) => s !== "")
        .map((s) => (/^\[F?\d+\]$/.test(s) ? { tag: s.slice(1, -1) } : { text: s })),
    );
}
