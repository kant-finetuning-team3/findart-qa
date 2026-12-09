import type {
  RagCitation,
  RagCitationGroup,
  RagCitationGroupBy,
  RagCitationNumbering,
  RagNumberedCitation,
} from "./types";

export interface GroupCitationsOptions {
  groupBy?: RagCitationGroupBy;
  numbering?: RagCitationNumbering;
}

/** 인용 항목에서 문서 그룹핑 키를 추출한다. */
export function resolveCitationGroupKey(
  citation: RagCitation,
  groupBy: RagCitationGroupBy = "docId",
): string {
  if (typeof groupBy === "function") {
    const resolved = groupBy(citation)?.trim();
    if (resolved) return resolved;
    return citation.docId || citation.docTitle || citation.id;
  }
  if (citation.groupKey?.trim()) {
    return citation.groupKey.trim();
  }
  if (groupBy === "docTitle") {
    return (citation.docTitle || citation.docId || citation.id).trim();
  }
  return (citation.docId || citation.docTitle || citation.id).trim();
}

/** 평면 인용 배열을 문서 단위 그룹과 계층/전역 번호로 구조화한다. */
export function groupCitations(
  citations: readonly RagCitation[],
  options: GroupCitationsOptions = {},
): RagCitationGroup[] {
  const { groupBy = "docId", numbering = "hierarchical" } = options;
  if (!citations || citations.length === 0) return [];

  const groupMap = new Map<string, RagCitationGroup>();
  const orderedGroups: RagCitationGroup[] = [];

  citations.forEach((citation, index) => {
    const key = resolveCitationGroupKey(citation, groupBy);
    let group = groupMap.get(key);
    if (!group) {
      group = {
        key,
        groupIndex: orderedGroups.length + 1,
        docId: citation.docId,
        docTitle: citation.docTitle,
        company: citation.company,
        docType: citation.docType,
        items: [],
      };
      groupMap.set(key, group);
      orderedGroups.push(group);
    }

    const globalIndex = index + 1;
    const itemIndex = group.items.length + 1;
    group.items.push({
      citation,
      globalIndex,
      groupIndex: group.groupIndex,
      itemIndex,
      displayNumber: String(globalIndex),
    });
  });

  // 그룹 크기가 확정된 뒤 계층 번호("1" vs "1-1", "1-2")를 최종 부여한다.
  for (const group of orderedGroups) {
    const isMulti = group.items.length >= 2;
    for (const item of group.items) {
      if (numbering === "global") {
        item.displayNumber = String(item.globalIndex);
      } else {
        item.displayNumber = isMulti
          ? `${group.groupIndex}-${item.itemIndex}`
          : String(group.groupIndex);
      }
    }
  }

  return orderedGroups;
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
  return matchedGroup ? matchedGroup.items : [];
}
