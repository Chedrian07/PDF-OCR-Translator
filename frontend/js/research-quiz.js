import { h, showToast } from './ui.js';
import { api, button, pathFor, onError } from './library.js';
import { select } from './research-records.js';
import { mathTextNodes } from './reader-render.js';

const levels = { easy: '기초', medium: '중급', hard: '심화' };

export async function quizPanel(doc, box, run, visit) {
  const base = pathFor(doc);
  const attempts = base + '/attempts';
  const storage = base + '/quiz';
  const count = h('input', { type: 'number', min: 1, max: 20, value: 5, required: true, 'aria-label': '문항 수' });
  const difficulty = select('난이도', levels, 'medium');
  const body = h('div', { class: 'quiz-body' });
  const progress = h('div', { class: 'quiz-history' });
  const sets = h('details', {}, h('summary', { text: '기존 문제로 새 회차 시작' }));
  let current, busy = false, version = 0, generation = 0;

  async function perform(work) {
    if (busy) return;
    busy = true;
    box.setAttribute('aria-busy', 'true');
    try { await work(); }
    finally {
      box.removeAttribute('aria-busy');
      busy = false;
    }
  }

  function render(attempt, wrong = false, graded = '') {
    current = attempt.attempt_id;
    try { sessionStorage.setItem(storage, current); } catch { /* Storage disabled. */ }
    const url = attempts + '/' + current;
    const score = '점수 ' + attempt.score + ' / ' + attempt.total + ' · ' + attempt.answered + '문항 제출';
    body.replaceChildren(h('h3', { text: score, 'aria-live': 'polite' }),
      h('progress', { max: attempt.total, value: attempt.answered, 'aria-label': '제출 진도' }),
      button(wrong ? '전체 보기' : '오답 복습', () => render(attempt, !wrong), {
        disabled: !wrong && attempt.answered === attempt.score,
      }), button('다시 풀기', () => perform(() => start(attempt.run_id))));
    if (attempt.previous_revision) body.append(h('p', { text: '이전 원문 버전의 회차입니다. 근거를 다시 확인하세요.' }));
    for (const [n, item] of attempt.items.entries()) {
      if (wrong && item.correct !== false) continue;
      const article = h('article', { class: 'quiz-item' },
        h('strong', {}, (n + 1) + '. ', ...mathTextNodes(item.prompt)));
      for (const [i, option] of item.options.entries()) {
        const choice = button('', () => perform(async () => {
          let next;
          try {
            next = await api(url + '/answers', 'POST', { item_id: item.id, choice: i });
          } catch (error) {
            if (error.status !== 409) throw error;
            next = await api(url);
            showToast('다른 접속자가 먼저 제출한 답을 불러왔습니다.', 'warn');
          }
          if (!box.isConnected) return;
          render(next, false, item.id);
          listAttempts().catch(onError);
        }), { disabled: item.choice != null, 'aria-pressed': String(item.choice === i) });
        if (item.answer === i) choice.append('✓ 정답 · ');
        choice.append(...mathTextNodes(option));
        article.append(choice);
      }
      if (item.choice == null) {
        if (item.hint) article.append(h('details', {}, h('summary', { text: '힌트' }), ...mathTextNodes(item.hint)));
      } else {
        const result = h('p', { tabindex: '-1', class: 'quiz-result' },
          item.correct ? '정답 · ' : '오답 · ', ...mathTextNodes(item.explanation));
        article.append(result, button(item.page + '쪽 근거', node => visit({
          ...item, location: attempt.previous_revision ? 'previous_revision' : undefined,
        }, node), { title: item.quote }));
        if (graded === item.id) requestAnimationFrame(() => result.focus({ preventScroll: true }));
      }
      body.append(article);
    }
  }

  async function start(rid) {
    const attempt = await api(base + '/quizzes/' + rid + '/attempts', 'POST', {});
    if (!box.isConnected) return;
    render(attempt);
    listAttempts().catch(onError);
  }

  async function listAttempts(cursor = 0) {
    const seq = ++version;
    const data = await api(attempts + '?cursor=' + cursor);
    if (!box.isConnected || seq !== version) return;
    if (!cursor) progress.replaceChildren();
    progress.querySelector('.more')?.remove();
    for (const row of data.items) {
      const action = row.answered < row.total ? '이어 풀기' : '채점 확인';
      const label = action + ' · ' + (levels[row.difficulty] || '퀴즈') + ' · ' + row.answered + '/' +
        row.total + '문항 제출 · ' + row.score + '점' + (row.previous_revision ? ' · 이전 버전' : '');
      progress.append(button(label, () => perform(async () => {
        const attempt = await api(attempts + '/' + row.attempt_id);
        if (!box.isConnected) return;
        render(attempt);
        await listAttempts();
        body.querySelector('h3').scrollIntoView({ block: 'nearest' });
      }), { 'aria-pressed': String(row.attempt_id === current) }));
    }
    if (data.next_cursor != null) progress.append(button('이전 회차', () => listAttempts(data.next_cursor), { class: 'more' }));
  }

  async function listSets(cursor = 0) {
    const seq = ++generation;
    const history = await api(base + '/results?kind=quiz&cursor=' + cursor);
    if (seq !== generation || !box.isConnected) return;
    if (!cursor) sets.querySelectorAll('button').forEach(node => node.remove());
    sets.querySelector('.more')?.remove();
    for (const row of history.items.filter(i => i.result)) {
      const label = row.result.quiz_count + '문항 · ' + new Date(row.created * 1000).toLocaleString() +
        (row.revision_id === doc.revision_id ? '' : ' · 이전 버전');
      sets.append(button(label, () => perform(() => start(row.run_id))));
    }
    if (history.next_cursor != null) sets.append(button('이전 문제', () => listSets(history.next_cursor), { class: 'more' }));
  }

  box.append(h('div', { class: 'research-row' }, count, difficulty, button('문제 생성', () => perform(async () => {
    if (!count.reportValidity()) return;
    const result = await run('quiz', { count: Number(count.value), difficulty: difficulty.value });
    if (result?.result && box.isConnected) {
      await start(result.run_id);
      listSets().catch(onError);
    }
  }))), body, h('strong', { text: '공용 풀이 기록' }),
  h('small', { text: '같은 회차의 답은 한 번만 제출할 수 있습니다. 다시 풀면 별도 회차로 기록됩니다.' }), progress, sets);

  let prior;
  try { prior = sessionStorage.getItem(storage); } catch { /* Storage disabled. */ }
  if (prior && /^attempt_[0-9a-f]{32}$/.test(prior)) {
    try {
      const saved = await api(attempts + '/' + prior);
      if (box.isConnected && !current && !busy) render(saved);
    } catch (error) {
      if (error.status !== 404) throw error;
    }
  }
  await Promise.all([listAttempts(), listSets()]);
}
