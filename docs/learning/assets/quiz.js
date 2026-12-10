// Local feedback only. No network calls or automatic learning-record writes.
document.querySelectorAll('.quiz').forEach(quiz => {
  quiz.querySelector('button').addEventListener('click', () => {
    const selected = quiz.querySelector('input:checked');
    const output = quiz.querySelector('output');
    if (!selected) { output.textContent = '请先选择一个答案。'; return; }
    const correct = selected.value === quiz.dataset.answer;
    output.textContent = (correct ? '正确。' : '再想一下。') + quiz.dataset.explanation;
  });
});
