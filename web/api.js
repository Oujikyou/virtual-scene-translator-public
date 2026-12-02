/* Local request API. No task state, DOM or automatic POST retries. */
globalThis.ContourApi = (() => {
  async function refreshSession(fetcher = fetch) {
    const response = await fetcher('/', {cache:'no-store', signal:AbortSignal.timeout(5000)});
    if (!response.ok) throw Error('工具页面读取失败，请重新打开 http://127.0.0.1:8766');
    const page = await response.text(), session = page.match(/\b(?:let|const)\s+token='([0-9a-f]+)'/);
    if (!session) throw Error('工具会话已失效，请重新打开 http://127.0.0.1:8766');
    return session[1];
  }
  async function request(path, data, {sessionToken, updateSession, fetcher = fetch}) {
    if (data !== undefined) {
      try {sessionToken = await refreshSession(fetcher); updateSession(sessionToken);}
      catch (error) {error.rejected = true; throw error;}
    }
    const response = await fetcher(path, {cache:'no-store', signal:AbortSignal.timeout(data===undefined?10000:15000),
      ...(data===undefined?{}:{method:'POST', headers:{'Content-Type':'application/json','X-Local-Token':sessionToken}, body:JSON.stringify(data)})});
    const result = await response.json();
    if (!response.ok) {const failure=Error(result.error||'请求失败');failure.rejected=true;throw failure;}
    return result;
  }
  return Object.freeze({refreshSession, request});
})();
