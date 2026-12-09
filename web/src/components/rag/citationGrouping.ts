import { normalizeLineSpan } from "./markdownParser";
import type {
  RagCitation,
  RagCitationGroup,
  RagCitationGroupBy,
  RagCitationNumbering,
  RagHighlightTarget,
  RagNumberedCitation,
} from "./types";

export interface GroupCitationsOptions {
  groupBy?: RagCitationGroupBy;
  numbering?: RagCitationNumbering;
}

/**
 * 인용 항목의 문서 그룹 키를 계산한다.
 * 명시적 citation.groupKey가 있으면 우선 사용하고, 없으면 groupBy 전략을 따른다.
 */
export function resolveCitationGroupKey(
  citation: RagCitation,
  groupBy: RagCitationGroupBy = "docId",
): string {
  if (typeof groupBy === "function") {
    return groupBy(citation) || citation.docId;
  }
  if (citation.groupKey?.trim()) {
    return citation.groupKey.trim();
  }
  if (groupBy === "docTitle") {
    return citation.docTitle.trim() || citation.docId;
  }
  return citation.docId;
}

/**
 * 평탄한 인용 배열을 문서 단위로 그룹화하고 계층 번호(1, 1-1, 1-2...) 또는 전역 번호를 부여한다.
 * 그룹 순서는 최초 등장 순서를 유지하며, 각 발췌의 원본 globalIndex(1-based)를 보존한다.
 */
export function groupCitations(
  citations: readonly RagCitation[],
  options: GroupCitationsOptions = {},
): RagCitationGroup[] {
  if (!citations || citations.length === 0) return [];
  const groupBy = options.groupBy ?? "docId";
  const numbering = options.numbering ?? "hierarchical";

  const groupMap = new Map<
    string,
    {
      key: string;
      groupIndex: number;
      docId: string;
      docTitle: string;
      department?: string;
      company?: string;
      docType?: string;
      rawItems: Array<{ citation: RagCitation; globalIndex: number }>;
    }
  >();

  citations.forEach((citation, index) => {
    const key = resolveCitationGroupKey(citation, groupBy);
    let bucket = groupMap.get(key);
    if (!bucket) {
      bucket = {
        key,
        groupIndex: groupMap.size + 1,
        docId: citation.docId,
        docTitle: citation.docTitle,
        department: citation.department,
        company: citation.company,
        docType: citation.docType,
        rawItems: [],
      };
      groupMap.set(key, bucket);
    }
    bucket.rawItems.push({ citation, globalIndex: index + 1 });
  });

  return Array.from(groupMap.values()).map((bucket) => {
    const isMulti = bucket.rawItems.length >= 2;
    const items: RagNumberedCitation[] = bucket.rawItems.map(
      ({ citation, globalIndex }, itemIdx) => {
        const itemIndex = itemIdx + 1;
        const displayNumber =
          numbering === "global"
            ? String(globalIndex)
            : isMulti
              ? `${bucket.groupIndex}-${itemIndex}`
              : String(bucket.groupIndex);
        return {
          citation,
          globalIndex,
          groupIndex: bucket.groupIndex,
          itemIndex,
          excerptIndex: itemIndex,
          displayNumber,
          displayIndex: displayNumber,
        };
      },
    );

    return {
      key: bucket.key,
      groupKey: bucket.key,
      groupIndex: bucket.groupIndex,
      docId: bucket.docId,
      docTitle: bucket.docTitle,
      department: bucket.department,
      company: bucket.company,
      docType: bucket.docType,
      items,
    };
  });
}

/** 활성 인용과 같은 그룹에 속한 형제 발췌 목록을 번호와 함께 반환한다. */
export function findSiblingCitations(
  citations: readonly RagCitation[],
  activeCitation: RagCitation | null | undefined,
  options: GroupCitationsOptions = {},
): RagNumberedCitation[] {
  if (!activeCitation || !citations || citations.length === 0) return [];
  const groups = groupCitations(citations, options);
  const matchedGroup = groups.find((group) =>
    group.items.some(
      (item) =>
        item.citation.sectionId === activeCitation.sectionId ||
        item.citation.id === activeCitation.id,
    ),
  );
  if (matchedGroup) return matchedGroup.items;

  const groupBy = options.groupBy ?? "docId";
  const activeKey = resolveCitationGroupKey(activeCitation, groupBy);
  const byKey = groups.find((group) => group.key === activeKey);
  return byKey ? byKey.items : [];
}

/** 활성 인용과 형제 발췌를 RagMarkdown 하이라이트 타깃 배열로 변환한다. */
export function buildSourceHighlightTargets(
  citation: RagCitation | null | undefined,
  siblingCitations?: RagNumberedCitation[],
): RagHighlightTarget[] {
  const targets: RagHighlightTarget[] = [];
  const seenIds = new Set<string>();

  if (siblingCitations && siblingCitations.length > 0) {
    for (const item of siblingCitations) {
      if (citation && item.citation.docId !== citation.docId) continue;
      const span = normalizeLineSpan(item.citation.lineSpan);
      if (!span) continue;
      const id =
        item.citation.sectionId ||
        item.citation.id ||
        `excerpt-${item.itemIndex}`;
      if (seenIds.has(id)) continue;
      seenIds.add(id);
      targets.push({
        id,
        span,
        lineSpan: span,
        active: Boolean(
          citation &&
            (item.citation.sectionId === citation.sectionId ||
              (citation.id && item.citation.id === citation.id)),
        ),
        label: item.displayIndex ?? item.displayNumber,
      });
    }
  }

  if (citation) {
    const activeSpan = normalizeLineSpan(citation.lineSpan);
    const activeId = citation.sectionId || citation.id || "active";
    if (activeSpan && !seenIds.has(activeId)) {
      targets.unshift({
        id: activeId,
        span: activeSpan,
        lineSpan: activeSpan,
        active: true,
        label: citation.excerptLabel,
      });
    }
  }

  return targets;
}
