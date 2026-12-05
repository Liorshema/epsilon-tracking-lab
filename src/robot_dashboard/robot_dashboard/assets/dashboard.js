/* Keep secondary parameter editors exclusive without touching any draft values. */
document.addEventListener('toggle', function (event) {
    const opened = event.target;
    if (!opened.open || !opened.matches('.component-parameters, .other-models')) return;
    const workspace = opened.closest('#component-cards');
    if (!workspace) return;
    workspace.querySelectorAll('.component-parameters[open], .other-models[open]').forEach(function (other) {
        if (other !== opened && !other.contains(opened)) other.open = false;
    });
}, true);

/* Opt-in real Dash HTTP timings. No requests, draft edits or persistent storage
 * are created by the profiler. Use dashboardCallbackTiming.start()/stop() in
 * DevTools; export dashboardCallbackTiming.rows after the intended UI actions.
 */
window.dashboardCallbackTiming = (function () {
    let original = null;
    let wrapped = null;
    const rows = [];
    return {
        rows: rows,
        start: function () {
            if (original) return;
            original = window.fetch;
            wrapped = function (input, options) {
                const url = typeof input === 'string' ? input : input.url;
                if (!url || !url.split('?')[0].endsWith('/_dash-update-component')) {
                    return original.apply(this, arguments);
                }
                const settings = Object.assign({}, options);
                const headers = new Headers(settings.headers || (input && input.headers));
                headers.set('X-Dashboard-Profile', '1');
                settings.headers = headers;
                let payload = {};
                try { payload = JSON.parse(settings.body); } catch (_) { /* no values logged */ }
                const started = performance.now();
                return original.call(this, input, settings).then(function (response) {
                    response.clone().text().then(function (body) {
                        const row = {
                            trigger: payload.changedPropIds || [],
                            output: payload.output || null,
                            status: response.status,
                            milliseconds: performance.now() - started,
                            serverTiming: response.headers.get('Server-Timing'),
                            responseBytes: new TextEncoder().encode(body).length
                        };
                        rows.push(row);
                        console.info('Dash callback', row);
                    }).catch(function (error) { console.warn('Callback profiling failed', error); });
                    return response;
                });
            };
            window.fetch = wrapped;
        },
        stop: function () {
            if (window.fetch === wrapped) window.fetch = original;
            original = wrapped = null;
        },
        clear: function () { rows.length = 0; }
    };
}());
