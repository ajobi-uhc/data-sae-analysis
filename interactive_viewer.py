"""
Interactive HTML viewer for exploring model comparison results.
"""

import json
from pathlib import Path
from typing import Dict, List


def create_interactive_viewer(comparison: Dict, results: List[Dict], output_dir: str = "./results"):
    """
    Create an interactive HTML viewer for exploring model comparison results.

    Args:
        comparison: Comparison data from compare_generators
        results: Full results from run_analysis
        output_dir: Directory to save the HTML file
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Prepare data for JavaScript
    viewer_data = {
        "comparison": comparison,
        "prompts": []
    }

    # Group results by prompt
    prompts_dict = {}
    for result in results:
        prompt = result["prompt"]
        model_id = result["model_id"]

        if prompt not in prompts_dict:
            prompts_dict[prompt] = {
                "prompt": prompt,
                "models": {}
            }

        prompts_dict[prompt]["models"][model_id] = {
            "response": result["response"],
            "top_latents": result["top_latents"]
        }

    viewer_data["prompts"] = list(prompts_dict.values())

    # Create HTML
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Model Comparison Viewer</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0a0a0a;
            color: #e0e0e0;
            padding: 20px;
            line-height: 1.6;
        }}

        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}

        header {{
            background: #1a1a1a;
            padding: 20px;
            border-radius: 8px;
            margin-bottom: 20px;
            border: 1px solid #333;
        }}

        h1 {{
            color: #00d9ff;
            margin-bottom: 10px;
        }}

        .controls {{
            display: flex;
            gap: 10px;
            align-items: center;
            margin-bottom: 20px;
            background: #1a1a1a;
            padding: 15px;
            border-radius: 8px;
            border: 1px solid #333;
        }}

        button {{
            background: #00d9ff;
            color: #0a0a0a;
            border: none;
            padding: 10px 20px;
            border-radius: 5px;
            cursor: pointer;
            font-weight: 600;
            transition: background 0.2s;
        }}

        button:hover {{
            background: #00b8d9;
        }}

        button:disabled {{
            background: #333;
            color: #666;
            cursor: not-allowed;
        }}

        .prompt-counter {{
            color: #999;
            font-size: 14px;
        }}

        .main-content {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}

        .prompt-section {{
            grid-column: 1 / -1;
            background: #1a1a1a;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #333;
        }}

        .prompt-text {{
            background: #0a0a0a;
            padding: 15px;
            border-radius: 5px;
            border-left: 3px solid #00d9ff;
            margin-top: 10px;
            font-family: 'Courier New', monospace;
        }}

        .model-card {{
            background: #1a1a1a;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #333;
        }}

        .model-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #333;
        }}

        .model-name {{
            color: #00d9ff;
            font-weight: 600;
            font-size: 16px;
        }}

        .response-section {{
            margin-bottom: 20px;
        }}

        .section-title {{
            color: #999;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 8px;
        }}

        .response-text {{
            background: #0a0a0a;
            padding: 15px;
            border-radius: 5px;
            border-left: 3px solid #666;
            min-height: 100px;
            white-space: pre-wrap;
        }}

        .latents-section {{
            margin-top: 15px;
        }}

        .latent-item {{
            background: #0a0a0a;
            padding: 10px;
            margin-bottom: 8px;
            border-radius: 5px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
            transition: all 0.2s;
            border: 1px solid transparent;
        }}

        .latent-item:hover {{
            border-color: #00d9ff;
            background: #151515;
        }}

        .latent-index {{
            color: #00d9ff;
            font-weight: 600;
            font-family: 'Courier New', monospace;
        }}

        .latent-value {{
            color: #999;
            font-size: 14px;
        }}

        .latent-bar {{
            flex: 1;
            margin: 0 15px;
            height: 6px;
            background: #222;
            border-radius: 3px;
            overflow: hidden;
        }}

        .latent-bar-fill {{
            height: 100%;
            background: linear-gradient(90deg, #00d9ff, #0099ff);
            transition: width 0.3s;
        }}

        .summary-section {{
            grid-column: 1 / -1;
            background: #1a1a1a;
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #333;
        }}

        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 15px;
            margin-top: 15px;
        }}

        .summary-item {{
            background: #0a0a0a;
            padding: 15px;
            border-radius: 5px;
            border-left: 3px solid #00d9ff;
        }}

        .summary-label {{
            color: #999;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 5px;
        }}

        .summary-value {{
            color: #00d9ff;
            font-size: 24px;
            font-weight: 600;
        }}

        .unique-latent {{
            display: inline-block;
            background: #00d9ff20;
            color: #00d9ff;
            padding: 2px 8px;
            border-radius: 3px;
            margin: 2px;
            font-size: 12px;
            font-family: 'Courier New', monospace;
        }}

        .modal {{
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.9);
            z-index: 1000;
            padding: 40px;
            overflow-y: auto;
        }}

        .modal-content {{
            max-width: 800px;
            margin: 0 auto;
            background: #1a1a1a;
            padding: 30px;
            border-radius: 8px;
            border: 1px solid #333;
            position: relative;
        }}

        .modal-close {{
            position: absolute;
            top: 20px;
            right: 20px;
            background: #333;
            color: #e0e0e0;
            border: none;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            cursor: pointer;
            font-size: 18px;
        }}

        .modal-close:hover {{
            background: #444;
        }}

        @media (max-width: 768px) {{
            .main-content {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🔍 Model Comparison Viewer</h1>
            <p>Interactive exploration of model responses and SAE latents</p>
        </header>

        <div class="controls">
            <button id="prevBtn" onclick="changePrompt(-1)">← Previous</button>
            <button id="nextBtn" onclick="changePrompt(1)">Next →</button>
            <span class="prompt-counter">
                Prompt <span id="currentPrompt">1</span> of <span id="totalPrompts">0</span>
            </span>
            <input type="number" id="promptInput" min="1" style="width: 80px; padding: 8px; background: #0a0a0a; border: 1px solid #333; color: #e0e0e0; border-radius: 5px;" placeholder="Jump to...">
            <button onclick="jumpToPrompt()">Go</button>
        </div>

        <div class="main-content">
            <div class="prompt-section">
                <div class="section-title">Prompt</div>
                <div class="prompt-text" id="promptText"></div>
            </div>

            <div class="model-card" id="model1Card"></div>
            <div class="model-card" id="model2Card"></div>
        </div>

        <div class="summary-section">
            <h2 style="color: #00d9ff; margin-bottom: 10px;">Overall Comparison</h2>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-label">Total Prompts</div>
                    <div class="summary-value" id="totalPromptsValue">0</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Avg Latent Overlap</div>
                    <div class="summary-value" id="avgOverlap">0%</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Total Unique Latents</div>
                    <div class="summary-value" id="totalUniqueLatents">0</div>
                </div>
            </div>

            <div style="margin-top: 20px;">
                <div class="section-title">Model 1 Unique Latents (Top 20)</div>
                <div id="model1UniqueLatents" style="margin-top: 10px;"></div>
            </div>

            <div style="margin-top: 20px;">
                <div class="section-title">Model 2 Unique Latents (Top 20)</div>
                <div id="model2UniqueLatents" style="margin-top: 10px;"></div>
            </div>
        </div>
    </div>

    <div id="latentModal" class="modal">
        <div class="modal-content">
            <button class="modal-close" onclick="closeModal()">×</button>
            <h2 style="color: #00d9ff; margin-bottom: 20px;">Latent Details</h2>
            <div id="modalContent"></div>
        </div>
    </div>

    <script>
        const data = {json.dumps(viewer_data, indent=2)};
        let currentPromptIndex = 0;

        function renderPrompt(index) {{
            if (index < 0 || index >= data.prompts.length) return;

            currentPromptIndex = index;
            const promptData = data.prompts[index];

            // Update prompt text
            document.getElementById('promptText').textContent = promptData.prompt;

            // Update counter
            document.getElementById('currentPrompt').textContent = index + 1;
            document.getElementById('totalPrompts').textContent = data.prompts.length;

            // Update buttons
            document.getElementById('prevBtn').disabled = index === 0;
            document.getElementById('nextBtn').disabled = index === data.prompts.length - 1;

            // Render model cards
            const modelIds = Object.keys(promptData.models);
            renderModelCard('model1Card', modelIds[0], promptData.models[modelIds[0]]);
            renderModelCard('model2Card', modelIds[1], promptData.models[modelIds[1]]);
        }}

        function renderModelCard(elementId, modelId, modelData) {{
            const card = document.getElementById(elementId);

            // Find max activation for scaling
            const maxActivation = Math.max(...modelData.top_latents.map(l => l[1]));

            const latentsHtml = modelData.top_latents.map((latent, idx) => {{
                const [latentIdx, value] = latent;
                const percentage = (value / maxActivation) * 100;
                return `
                    <div class="latent-item" onclick="showLatentDetails('${{modelId}}', ${{latentIdx}}, ${{value}})">
                        <span class="latent-index">L${{latentIdx}}</span>
                        <div class="latent-bar">
                            <div class="latent-bar-fill" style="width: ${{percentage}}%"></div>
                        </div>
                        <span class="latent-value">${{value.toFixed(3)}}</span>
                    </div>
                `;
            }}).join('');

            card.innerHTML = `
                <div class="model-header">
                    <div class="model-name">${{modelId}}</div>
                </div>
                <div class="response-section">
                    <div class="section-title">Response</div>
                    <div class="response-text">${{modelData.response}}</div>
                </div>
                <div class="latents-section">
                    <div class="section-title">Top Activated Latents</div>
                    ${{latentsHtml}}
                </div>
            `;
        }}

        function changePrompt(delta) {{
            renderPrompt(currentPromptIndex + delta);
        }}

        function jumpToPrompt() {{
            const input = document.getElementById('promptInput');
            const index = parseInt(input.value) - 1;
            if (index >= 0 && index < data.prompts.length) {{
                renderPrompt(index);
                input.value = '';
            }}
        }}

        function showLatentDetails(modelId, latentIdx, value) {{
            const modal = document.getElementById('latentModal');
            const content = document.getElementById('modalContent');

            // Find all prompts where this latent appears for this model
            const appearances = [];
            data.prompts.forEach((promptData, idx) => {{
                const modelData = promptData.models[modelId];
                const latent = modelData.top_latents.find(l => l[0] === latentIdx);
                if (latent) {{
                    appearances.push({{
                        promptIdx: idx + 1,
                        prompt: promptData.prompt,
                        response: modelData.response,
                        value: latent[1]
                    }});
                }}
            }});

            const appearancesHtml = appearances.slice(0, 5).map(app => `
                <div style="background: #0a0a0a; padding: 15px; margin-bottom: 10px; border-radius: 5px; cursor: pointer;" onclick="renderPrompt(${{app.promptIdx - 1}}); closeModal();">
                    <div style="color: #999; font-size: 12px; margin-bottom: 5px;">Prompt #${{app.promptIdx}} (activation: ${{app.value.toFixed(3)}})</div>
                    <div style="color: #e0e0e0; margin-bottom: 8px;">${{app.prompt.substring(0, 100)}}...</div>
                    <div style="color: #999; font-size: 14px;">${{app.response.substring(0, 150)}}...</div>
                </div>
            `).join('');

            content.innerHTML = `
                <div style="margin-bottom: 20px;">
                    <div style="color: #999; font-size: 12px; margin-bottom: 5px;">LATENT INDEX</div>
                    <div style="color: #00d9ff; font-size: 32px; font-weight: 600; font-family: 'Courier New', monospace;">L${{latentIdx}}</div>
                </div>

                <div style="margin-bottom: 20px;">
                    <div style="color: #999; font-size: 12px; margin-bottom: 5px;">MODEL</div>
                    <div style="color: #e0e0e0; font-size: 16px;">${{modelId}}</div>
                </div>

                <div style="margin-bottom: 20px;">
                    <div style="color: #999; font-size: 12px; margin-bottom: 5px;">CURRENT ACTIVATION</div>
                    <div style="color: #00d9ff; font-size: 24px; font-weight: 600;">${{value.toFixed(3)}}</div>
                </div>

                <div>
                    <div style="color: #999; font-size: 12px; margin-bottom: 10px;">APPEARS IN ${{appearances.length}} PROMPTS (showing top 5)</div>
                    ${{appearancesHtml}}
                </div>
            `;

            modal.style.display = 'block';
        }}

        function closeModal() {{
            document.getElementById('latentModal').style.display = 'none';
        }}

        // Close modal on outside click
        window.onclick = function(event) {{
            const modal = document.getElementById('latentModal');
            if (event.target === modal) {{
                closeModal();
            }}
        }}

        // Keyboard navigation
        document.addEventListener('keydown', function(event) {{
            if (event.key === 'ArrowLeft') {{
                changePrompt(-1);
            }} else if (event.key === 'ArrowRight') {{
                changePrompt(1);
            }} else if (event.key === 'Escape') {{
                closeModal();
            }}
        }});

        // Initialize summary
        function initSummary() {{
            document.getElementById('totalPromptsValue').textContent = data.prompts.length;

            if (data.comparison) {{
                // Calculate average overlap
                const avgOverlap = data.comparison.avg_overlap_percentage || 0;
                document.getElementById('avgOverlap').textContent = avgOverlap.toFixed(1) + '%';

                // Get unique latents
                const model1Unique = data.comparison.model1_unique_latents || [];
                const model2Unique = data.comparison.model2_unique_latents || [];

                document.getElementById('totalUniqueLatents').textContent =
                    model1Unique.length + model2Unique.length;

                // Render unique latents (top 20)
                document.getElementById('model1UniqueLatents').innerHTML =
                    model1Unique.slice(0, 20).map(l => `<span class="unique-latent">L${{l}}</span>`).join('');

                document.getElementById('model2UniqueLatents').innerHTML =
                    model2Unique.slice(0, 20).map(l => `<span class="unique-latent">L${{l}}</span>`).join('');
            }}
        }}

        // Initialize
        initSummary();
        renderPrompt(0);
    </script>
</body>
</html>"""

    html_path = output_path / "interactive_viewer.html"
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return str(html_path)
