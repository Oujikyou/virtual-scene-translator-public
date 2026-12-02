/* UE connection state and refresh only; never reads AI status or submits jobs. */
globalThis.ContourUE = (() => {
  function state(envelope = {}) {
    const health = envelope.ue || {}, ready = Boolean(health.ok && health.world && health.ready !== false && !health.play_mode && !health.busy);
    const diagnoses={bridge_not_running:'桥接未启动。重启 UE 后需重新执行下方连接命令。',bridge_timeout:'桥接响应超时。请检查 UE 是否正在加载或阻塞。'};
    const reason = diagnoses[envelope.ue_error_code] || envelope.ue_error || (health.play_mode ? '请停止 Play / Simulate' : health.busy ? '已有生成任务' : health.ready === false ? '编辑器回调未运行，请重新连接' : '请在 UE 执行下方连接命令');
    return {ready, message: ready ? 'UE 已连接：' + health.world : 'UE 未就绪：' + reason,
      connectCommand: typeof envelope.connect_command === 'string' ? envelope.connect_command : null,
      setupOpen: !health.play_mode && !health.busy && (!health.ok || health.ready === false)};
  }
  async function refresh(request, render) {
    let connection;
    try {connection = state(await request('/api/ue'));}
    catch (error) {connection = state({ue_error: error.message || 'UE 连接检查失败'});}
    render(connection);
    return connection.ready;
  }
  function shouldRefresh(previous, current) {
    const running = ['analyzing', 'generating', 'recovering'];
    return running.includes(previous) && !running.includes(current);
  }
  return Object.freeze({state, refresh, shouldRefresh});
})();
