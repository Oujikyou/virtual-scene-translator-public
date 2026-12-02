/* Plan/data controls stay separate from image analysis and UE job polling. */
(function () {
  function bind({api, element, download, busy, imported, report}) {
    element('import-plan').addEventListener('click', () => {
      if (!busy()) element('plan-file').click();
    });
    element('plan-file').addEventListener('change', async event => {
      const file = event.target.files[0];
      if (!file || busy()) return;
      try {
        if (file.size > 512 * 1024) throw new Error('场景方案不能超过 512 KB。');
        const result = await api('/api/plan/import', JSON.parse(await file.text()));
        await imported(result.job_id);
      } catch (error) { report(error.message); }
      finally { event.target.value = ''; }
    });
    element('export-plan').addEventListener('click', async () => {
      if (busy()) return;
      try { download(await api('/api/plan/export', {}), 'scene-plan.json'); }
      catch (error) { report(error.message); }
    });
    element('export-sample').addEventListener('click', async () => {
      if (busy()) return;
      if (!element('sample-reviewed').checked) {
        report('请先确认方案质量、文本和数据已脱敏。'); return;
      }
      try {
        const sample = await api('/api/samples/export', {review:'accepted', split:'train', image_ref:null});
        download(sample, 'reviewed-sample.json');
      } catch (error) { report(error.message); }
    });
  }
  globalThis.SceneTranslationUI = Object.freeze({bind});
})();
