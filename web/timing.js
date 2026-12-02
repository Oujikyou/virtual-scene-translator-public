/* Pure duration and estimated progress; this module never controls job completion. */
globalThis.ContourTiming = (() => {
  function duration(seconds){const value=Math.max(0,Math.ceil(seconds));return String(Math.floor(value/60)).padStart(2,'0')+':'+String(value%60).padStart(2,'0');}
  function estimate(timing, elapsedSeconds, nowMs=Date.now()){
    const total=Math.max(1,Number(timing.estimated_total_seconds)||180),since=Math.max(0,(nowMs-timing.receivedAt)/1000);
    const remaining=Math.max(0,Number.isFinite(timing.remaining_seconds)?timing.remaining_seconds-since:total-elapsedSeconds);
    const reported=Number(timing.estimated_progress);
    return {total,remaining,overdue:timing.exceeded_estimate||remaining<=0,
      percent:Math.min(95,Math.max(0,Number.isFinite(reported)?reported:elapsedSeconds/total*95))};
  }
  return Object.freeze({duration,estimate});
})();
