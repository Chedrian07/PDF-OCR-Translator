import { el, state } from './state.js';

export function readWorkflow() {
  return el.workflowRadios?.find((radio) => radio.checked)?.value === 'markdown_zip'
    ? 'markdown_zip' : 'reader';
}

export function renderWorkflowChoice(workflow = readWorkflow()) {
  const compact = workflow === 'markdown_zip';
  if (el.workflowRadios) el.workflowRadios.forEach((radio) => { radio.checked = radio.value === workflow; });
  if (!state.uploading && el.uploadBtn) el.uploadBtn.textContent = compact ? 'Markdown ZIP 만들기' : '변환 시작';
  if (el.workflowHelp) el.workflowHelp.hidden = !compact;
  if (el.readerFeatures) el.readerFeatures.hidden = compact;
  if (el.serviceHeading) el.serviceHeading.textContent = compact ? 'PDF를 Markdown과 이미지로 받으세요' : '논문을 읽고 근거를 기록하세요';
  if (el.serviceDescription) el.serviceDescription.textContent = compact
    ? 'PDF를 업로드하면 원문 Markdown, 추출 이미지, 모든 원본 페이지 이미지를 하나의 ZIP으로 만듭니다. 번역 설정 없이 사용할 수 있습니다.'
    : '로컬 OCR로 문서를 변환합니다. 외부 전송은 업로드 전이나 문서별 설정에서 차단할 수 있습니다.';
}

export function setupWorkflowChoice() {
  el.workflowRadios.forEach((radio) => radio.addEventListener('change', () => renderWorkflowChoice()));
  renderWorkflowChoice();
}
