import { sanitizeInlineLabel } from "@/components/rag/markdownParser";
import type {
  RagCitation,
  RagHighlightTarget,
  RagNumberedCitation,
} from "@/components/rag/types";
import { normalizeLineSpan } from "@/lib/rag-api";

/**
 * 동일 문서(docId) 내 활성 발췌와 형제 발췌를 RagMarkdown highlightTargets 배열로 구성한다.
 */
export function buildSourceHighlightTargets(
  citation: RagCitation,
  siblingCitations: RagNumberedCitation[] = [],
): RagHighlightTarget[] {
  const sameDocSiblings = siblingCitations.filter(
    (item) => item.citation.docId === citation.docId,
  );

  if (sameDocSiblings.length > 0) {
    return sameDocSiblings.map((item) => ({
      id: item.citation.sectionId,
      label: sanitizeInlineLabel(item.displayNumber),
      heading: sanitizeInlineLabel(item.citation.sectionHeading),
      lineSpan: item.citation.lineSpan,
      active: item.citation.sectionId === citation.sectionId,
    }));
  }

  return [
    {
      id: citation.sectionId,
      heading: sanitizeInlineLabel(citation.sectionHeading),
      lineSpan: citation.lineSpan,
      active: true,
    },
  ];
}

/**
 * 상단 형제 발췌 점프 칩에 표시할 간결한 위치·라벨 문구를 생성한다.
 */
export function formatSiblingChipLabel(citation: RagCitation): string {
  const span = normalizeLineSpan(citation.lineSpan);
  if (span) {
    return `${span[0]}~${span[1]}행`;
  }
  const trimmedLabel = citation.excerptLabel
    ? sanitizeInlineLabel(citation.excerptLabel)
    : "";
  if (trimmedLabel) {
    return trimmedLabel;
  }
  return sanitizeInlineLabel(citation.sectionHeading);
}
