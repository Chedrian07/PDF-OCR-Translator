import { h } from './ui.js';
import { button } from './library.js';
import { mathTextNodes } from './reader-render.js';
import { evidenceButtons, select } from './research-records.js';

const verdicts = { agree: '동의', disagree: '반론', uncertain: '판단 유보' };
const issues = {
  number: '수치·비교 범위', unit: '단위', cells: '행렬 기호·순서', formula: '수식',
  fragment: '중복 또는 불완전한 발췌', interpretation: '해석 대조 필요',
  quote_changed: '인용 문구와 실제 원문이 다름', no_evidence: '근거 미확인', visual: '이미지 판독 확인 필요',
};

export function pageRanges(pages) {
  const sorted = [...new Set(pages)].sort((a, b) => a - b);
  const ranges = [];
  for (let i = 0; i < sorted.length; i++) {
    const first = sorted[i];
    while (sorted[i + 1] === sorted[i] + 1) i++;
    ranges.push(first === sorted[i] ? String(first) : first + '–' + sorted[i]);
  }
  return ranges.join(', ');
}

export function renderCoverage(result, card, visit) {
  const { used_pages: used, missing_pages: missing, page_count: total, mode } = result.coverage;
  const kind = { auto: '자동 검색', pages: '쪽 지정', full: '전체 문서' }[mode] || '사용';
  card.append(h('p', { class: 'coverage', text: kind + ' · ' + used.length + '/' + total +
    '쪽 분석 · ' + pageRanges(used) + (missing.length ? ' · 확인 필요 ' + pageRanges(missing) + '쪽' : '') +
    (result.image_used ? ' · 이미지 사용' : ' · 텍스트') + (result.cache_hit ? ' · 캐시' : '') }));
  if (result.part_coverage?.length > 1) {
    const title = result.parts + '개 구간 · 통합 ' + result.merge_steps + '회';
    const details = h('details', { class: 'coverage' }, h('summary', { text: title }));
    details.ontoggle = () => {
      if (!details.open || details.childElementCount > 1) return;
      for (const part of result.part_coverage) {
        const label = part.index + ' · ' + pageRanges(part.pages) + '쪽' + (part.cache_hit ? ' · 재사용' : '');
        details.append(button(label, b => visit({ page: part.pages[0], location: 'page_only' }, b)));
      }
    };
    card.append(details);
  }
}

export function reviewOptions(catalog, sourceModel, image, externalAllowed) {
  const options = {};
  for (const provider of catalog?.providers || []) {
    if (!provider.available || (provider.remote && !externalAllowed)) continue;
    for (const model of provider.models || []) {
      if (model === sourceModel || (image && !provider.capabilities?.[model]?.vision)) continue;
      options[provider.id + '/' + model] = provider.label + ' · ' + model;
    }
  }
  return options;
}

export function reviewControls(doc, run, getCatalog, preferred, submit) {
  const panel = h('details', { class: 'verify-options' }, h('summary', { text: '심층 검증' }));
  const result = run.result;
  const content = h('div');
  panel.append(content);
  panel.ontoggle = () => {
    if (!panel.open) return;
    if (doc.revision_id !== run.revision_id || result.evidence.some(item => item.location === 'previous_revision')) {
      content.replaceChildren(h('p', { text: '게시본이 변경되어 새 분석이 필요합니다.' }));
      return;
    }
    const options = reviewOptions(getCatalog(), run.model, result.image_used, doc.external_allowed);
    const choice = preferred.provider + '/' + preferred.model;
    if (!Object.keys(options).length) {
      content.replaceChildren(h('p', { text: result.image_used
        ? '원답과 다른 이미지 지원 모델이 필요합니다.'
        : '이 문서에 사용할 수 있는 다른 모델이 필요합니다.' }));
      return;
    }
    const picker = select('검증 모델', { '': '다른 모델 선택', ...options }, Object.hasOwn(options, choice) ? choice : '');
    const pages = result.coverage.used_pages;
    const description = '원답과 ' + pageRanges(pages) + '쪽 근거' + (result.image_used ? ', 저장한 이미지 1개' : '');
    const start = button('검증 요청', async node => {
      const key = picker.value;
      if (!key || !Object.hasOwn(options, key)) return;
      const split = key.indexOf('/');
      if (!confirm(options[key] + '에 ' + description + '를 보낼까요? 추가 비용이 발생할 수 있습니다.')) return;
      node.disabled = true;
      try {
        await submit('verify', { provider: key.slice(0, split), model: key.slice(split + 1),
          result_id: run.run_id, scope: { mode: 'pages', pages }, selection: null });
      } finally {
        node.disabled = false;
      }
    });
    start.disabled = !picker.value;
    picker.onchange = () => { start.disabled = !picker.value; };
    content.replaceChildren(h('small', { text: '전송 범위 · ' + description }), picker, start);
  };
  return panel;
}

function renderChart(chart) {
  const warnings = { axes: '축 제목 누락', legend: '범례 누락·중복', series: '범례와 계열 불일치',
    values: '값 누락·개수 불일치', inconsistent: '구간별 판독 결과가 다름' };
  const summary = h('details', { open: true, class: 'chart-reading' },
    h('summary', { text: '그래프 판독 · 원문 대조 필요' }),
    h('p', { text: '세로축 · ' + (chart.y_label || '확인 필요') }),
    h('p', { text: '범례 · ' + (chart.legend.join(', ') || '확인 필요') }));
  if (chart.issues.length) summary.append(h('strong', { text: chart.issues.map(code => warnings[code]).join(' · ') }));
  if (!chart.x_labels.length) return summary;
  const table = h('table', {}, h('thead', {}, h('tr', {},
    h('th', { scope: 'col', text: '가로축' }),
    ...chart.series.map(row => h('th', { scope: 'col', text: row.name })))));
  const body = h('tbody');
  for (const [i, name] of chart.x_labels.entries()) {
    body.append(h('tr', {}, h('th', { scope: 'row', text: name || '미확인' }),
      ...chart.series.map(row => h('td', { text: row.values[i] || '미확인' }))));
  }
  table.append(body);
  summary.append(h('div', { tabindex: '0', role: 'region', 'aria-label': '그래프 판독값' }, table));
  return summary;
}

export function renderClaims(doc, run, card, visit) {
  const result = run.result;
  if (result.image_used && result.chart) card.append(renderChart(result.chart));
  if (result.comparison) {
    const summary = h('details', { open: true, class: 'verification-summary' },
      h('summary', { text: '원답과 비교 · ' + result.comparison.model }));
    for (const item of result.comparison.claims) {
      summary.append(h('div', { class: 'claim-comparison', 'data-verdict': item.verdict },
        h('strong', { text: item.claim_number + ' · ' + verdicts[item.verdict] }),
        h('p', {}, ...mathTextNodes(item.original))));
    }
    card.append(summary);
  }
  const shownImages = new Set();
  const cited = new Set();
  for (const claim of result.claims) {
    const part = h('div', { class: 'answer-claim', 'data-check': claim.value_check });
    if (claim.term) {
      const term = claim.term;
      const name = [term.english, term.korean, term.abbreviation].filter(Boolean).join(' · ');
      part.append(h('strong', { text: name }));
      if (run.revision_id === doc.revision_id) {
        part.append(button('범위 내 첫 등장 · ' + term.first_page + '쪽', b => visit({
          page: term.first_page, quote: term.first_quote,
        }, b)));
      }
    }
    if (claim.category) part.append(h('small', { text: claim.category }));
    if (claim.claim_number) part.append(h('strong', { text: '주장 ' + claim.claim_number + ' 검토' }));
    const status = { matched: '내용 일치', mismatch: '불일치', needs_review: '확인 필요' }[claim.value_check];
    const details = (claim.issues || []).map(code => issues[code]).filter(Boolean);
    const references = result.evidence.filter(ev => {
      if (!claim.evidence_ids.includes(ev.evidence_id)) return false;
      cited.add(ev.evidence_id);
      if (ev.has_image && shownImages.has(ev.evidence_id)) return false;
      if (ev.has_image) shownImages.add(ev.evidence_id);
      return true;
    });
    part.append(h('p', {}, ...mathTextNodes(claim.text)),
      h('small', { class: 'claim-check', text: [status, ...details].join(' · ') }),
      evidenceButtons(doc, references, visit));
    card.append(part);
  }
  card.append(evidenceButtons(doc, result.evidence.filter(ev => !cited.has(ev.evidence_id)), visit));
}
