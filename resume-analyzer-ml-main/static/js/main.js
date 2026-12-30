document.addEventListener('DOMContentLoaded', function () {
    // --- Drag & drop upload ---
    const uploadZone = document.getElementById('upload-zone');
    const fileInput = document.getElementById('resume');
    const browseBtn = document.getElementById('browse-btn');
    const fileNameDisplay = document.getElementById('file-name-display');
    const uploadForm = document.getElementById('upload-form');
    const analyzeBtn = document.getElementById('analyze-btn');

    if (uploadZone && fileInput) {
        const showFileName = (file) => {
            if (file) fileNameDisplay.textContent = `Selected: ${file.name}`;
        };

        browseBtn.addEventListener('click', () => fileInput.click());
        uploadZone.addEventListener('click', (e) => {
            if (e.target !== browseBtn) fileInput.click();
        });
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length) showFileName(fileInput.files[0]);
        });

        ['dragenter', 'dragover'].forEach((evt) => {
            uploadZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadZone.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach((evt) => {
            uploadZone.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadZone.classList.remove('dragover');
            });
        });

        uploadZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt && dt.files.length) {
                fileInput.files = dt.files;
                showFileName(dt.files[0]);
            }
        });

        if (uploadForm) {
            uploadForm.addEventListener('submit', () => {
                if (fileInput.files.length) {
                    analyzeBtn.disabled = true;
                    analyzeBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span> Analyzing with ResumeIQ...';
                }
            });
        }
    }

    // --- Job Description Comparison (AJAX) ---
    const jdForm = document.getElementById('jd-compare-form');
    const jdBtn = document.getElementById('jd-compare-btn');
    const jdResults = document.getElementById('jd-results');

    if (jdForm && jdResults) {
        jdForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            jdBtn.disabled = true;
            jdBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Comparing...';

            try {
                const formData = new FormData(jdForm);
                const resp = await fetch('/compare-jd', { method: 'POST', body: formData });
                const data = await resp.json();

                if (!resp.ok) {
                    jdResults.className = 'alert alert-danger mt-4';
                    jdResults.textContent = data.error || 'Comparison failed.';
                    return;
                }

                const matchedHtml = data.matched_skills.length
                    ? data.matched_skills.map(s => `<span class="badge rounded-pill skill-badge-matched m-1">${s}</span>`).join('')
                    : '<span class="text-muted small">None</span>';
                const missingHtml = data.missing_skills.length
                    ? data.missing_skills.map(s => `<span class="badge rounded-pill skill-badge-missing m-1">${s}</span>`).join('')
                    : '<span class="text-muted small">None</span>';
                const tipsHtml = data.suggestions.map(t => `<li class="small text-muted">${t}</li>`).join('');

                jdResults.className = 'mt-4 p-4 rounded-3 bg-light border';
                jdResults.innerHTML = `
                    <div class="row g-3 mb-3 text-center">
                        <div class="col-md-4"><div class="bg-white p-3 rounded-3 shadow-sm"><div class="small text-muted">Overall JD Match</div><div class="fs-3 fw-800 text-violet">${data.overall_match_score}%</div></div></div>
                        <div class="col-md-4"><div class="bg-white p-3 rounded-3 shadow-sm"><div class="small text-muted">Skill Overlap</div><div class="fs-3 fw-800">${data.skill_match_percentage}%</div></div></div>
                        <div class="col-md-4"><div class="bg-white p-3 rounded-3 shadow-sm"><div class="small text-muted">Text Similarity</div><div class="fs-3 fw-800">${data.text_similarity}%</div></div></div>
                    </div>
                    <p class="small text-muted mb-3"><em>${data.formula_note}</em></p>
                    <p class="small fw-semibold mb-1">Matched JD Skills</p>
                    <div class="mb-3">${matchedHtml}</div>
                    <p class="small fw-semibold mb-1">Missing JD Skills</p>
                    <div class="mb-3">${missingHtml}</div>
                    <p class="small fw-semibold mb-1">Alignment Suggestions</p>
                    <ul class="mb-0">${tipsHtml}</ul>
                `;
            } catch (err) {
                jdResults.className = 'alert alert-danger mt-4';
                jdResults.textContent = 'Network error while comparing job description.';
            } finally {
                jdBtn.disabled = false;
                jdBtn.innerHTML = '<i class="bi bi-search me-1"></i> Compare Now';
            }
        });
    }
});