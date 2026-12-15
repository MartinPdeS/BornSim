// Plotly.js 3.5.0 can blend even fully opaque scalar surfaces.
// See https://github.com/plotly/plotly.py/issues/5268 for the related
// translucent case. Keep private WebGL access here and fall back to Plotly
// when these internals are unavailable. Sorting is local to each trace.
(() => {
    const plot = document.getElementById('{plot_id}');
    const previous = new WeakMap();
    let pending = false;

    function updateDepth() {
        pending = false;
        const scene = plot._fullLayout?.scene?._scene;
        if (!scene?.traces || !scene.glplot?.redraw) return;
        let changed = false;
        for (const trace of Object.values(scene.traces)) {
            const data = trace.data;
            const mesh = trace.mesh;
            if (!data?.meta?.bornsim_levels || !mesh?.triangleCount || !mesh.opacity) continue;
            if (mesh.opacity === 1) {
                if (mesh.hasAlpha === true) {
                    mesh.hasAlpha = false;
                    changed = true;
                }
                continue;
            }

            const {positions, cells, intensity, _model: model} = mesh;
            const {eye, center: target} = plot._fullLayout.scene.camera ?? {};
            if (!positions || !cells || !intensity || !model || !eye || !target) continue;
            if (typeof mesh.update !== 'function' || !data.lighting) continue;
            // Project triangle centers onto the camera axis. The model
            // matrix accounts for physical aspect ratio and reversed depth.
            const weights = [0, 4, 8].map(i =>
                (eye.x - target.x) * model[i] + (eye.y - target.y) * model[i + 1] +
                (eye.z - target.z) * model[i + 2]);
            const last = previous.get(mesh);
            if (last?.cells === cells && weights.every((w, i) => Math.abs(w - last.weights[i]) < 1e-6)) continue;

            // Back-to-front centroid order approximates blending for nested surfaces.
            const depth = positions.map(p =>
                p[0] * weights[0] + p[1] * weights[1] + p[2] * weights[2]);
            const center = cell => depth[cell[0]] + depth[cell[1]] + depth[cell[2]];
            const ordered = cells.slice().sort((a, b) => center(a) - center(b));
            mesh.update({
                positions, cells: ordered, vertexIntensity: intensity,
                vertexIntensityBounds: [data.cmin, data.cmax], opacity: mesh.opacity,
                vertexNormalsEpsilon: data.lighting.vertexnormalsepsilon,
                faceNormalsEpsilon: data.lighting.facenormalsepsilon,
                useFacetNormals: data.flatshading
            });
            previous.set(mesh, {cells: mesh.cells, weights});
            changed = true;
        }
        if (changed) scene.glplot.redraw();
    }

    function scheduleDepth() {
        if (pending) return;
        pending = true;
        requestAnimationFrame(updateDepth);
    }
    plot.on('plotly_relayout', scheduleDepth);
    plot.on('plotly_afterplot', scheduleDepth);
    plot.on('plotly_restyle', scheduleDepth);
    scheduleDepth();
})();
