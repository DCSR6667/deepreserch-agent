import gradio as gr
import asyncio
import tempfile
import os
from datetime import datetime
from typing import Optional, Tuple, AsyncGenerator
from main import generate_sub_queries, search_queries, write_report_stream


from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib import colors

from gradio.themes import Soft

# ============================================================================
# CORE RESEARCH FUNCTION
# ============================================================================

async def run_research(topic: str) -> AsyncGenerator[Tuple[str, str], None]:
    if not topic or not topic.strip():
        yield "⚠️ Please enter a valid research topic.", ""
        return
    
    sub_queries_text = ""
    report_text = ""
    
    # 1. Generate Sub-queries
    try:
        sub_queries_text = "🧠 Generating research questions...\n\n"
        yield sub_queries_text, report_text
        
        sub_queries_response = await generate_sub_queries(topic)
        query_list = [item.query for item in sub_queries_response.subqueries]
        
        sub_queries_text = "## Research Questions\n\n"
        for i, q in enumerate(query_list, 1):
            sub_queries_text += f"{i}. {q}\n"
        sub_queries_text += f"\n✅ Generated {len(query_list)} focused questions\n"
        
        yield sub_queries_text, report_text
        
    except Exception as e:
        yield f"❌ Error generating sub-queries: {str(e)}", ""
        return
    
    # 2. Search
    try:
        sub_queries_text += "\n🔎 Searching the web for each question...\n"
        yield sub_queries_text, report_text
        
        search_results = await search_queries(query_list)
        res = "\n\n".join(search_results)
        
        sub_queries_text += "✅ Search completed. Crafting your report next...\n"
        yield sub_queries_text, report_text
        
    except Exception as e:
        yield sub_queries_text, f"❌ Error during search: {str(e)}"
        return
    
    # 3. Write Report
    try:
        sub_queries_text += "\n✍️ Writing your research report...\n"
        yield sub_queries_text, "Generating report..."
        
        report_text = ""
        async for chunk in write_report_stream(res):
            if chunk and chunk.strip():
                report_text += chunk
                yield sub_queries_text, report_text
        
        if not report_text.strip():
            yield sub_queries_text, "No content generated. Please try again with a clearer topic."
            return
        
        sub_queries_text += "🎉 Report complete! You can now review it or download as PDF.\n"
        yield sub_queries_text, report_text
        
    except Exception as e:
        yield sub_queries_text, f"❌ Error generating report: {str(e)}"
        return


# ============================================================================
# PDF UTILITY FUNCTION (Markdown style)
# ============================================================================
def create_pdf_file(report: str, topic: str) -> Optional[str]:
    """
    Take a Markdown string (report) and generate a beautiful, user‑friendly PDF.
    Supports:
      - Headings: #, ##, ###
      - Paragraphs
      - Bullet lists: -, *
      - Numbered lists: 1. 2. ...
      - Code blocks: ``` ... ```
      - Blockquotes: >
    Returns the PDF file path, or None if there is no content.
    """
    if not report or not report.strip():
        return None

    # ---------- Output file path ----------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = "".join(
        c for c in topic if c.isalnum() or c in (" ", "-", "_")
    ).strip()[:50]
    filename = (
        f"research_{safe_topic}_{timestamp}.pdf"
        if safe_topic
        else f"research_report_{timestamp}.pdf"
    )
    filepath = os.path.join(tempfile.gettempdir(), filename)

    try:
        # ---------- Document setup ----------
        doc = SimpleDocTemplate(
            filepath,
            pagesize=letter,
            rightMargin=50,
            leftMargin=50,
            topMargin=60,
            bottomMargin=50,
        )

        base_styles = getSampleStyleSheet()

        # ---------- Styles ----------
        title_style = base_styles["Title"]
        title_style.alignment = TA_LEFT

        h1 = ParagraphStyle(
            "Heading1",
            parent=base_styles["Heading1"],
            fontSize=18,
            leading=22,
            spaceAfter=10,
        )
        h2 = ParagraphStyle(
            "Heading2",
            parent=base_styles["Heading2"],
            fontSize=15,
            leading=19,
            spaceAfter=8,
        )
        h3 = ParagraphStyle(
            "Heading3",
            parent=base_styles["Heading3"],
            fontSize=13,
            leading=17,
            spaceAfter=6,
        )
        body = ParagraphStyle(
            "Body",
            parent=base_styles["BodyText"],
            fontSize=10.5,
            leading=14,
            spaceAfter=4,
        )
        bullet = ParagraphStyle(
            "Bullet",
            parent=body,
            leftIndent=18,
            bulletIndent=9,
        )
        code_style = ParagraphStyle(
            "Code",
            parent=base_styles["Code"],
            fontName="Courier",
            fontSize=9,
            leading=12,
            backColor=colors.whitesmoke,
            leftIndent=12,
            rightIndent=12,
            spaceBefore=4,
            spaceAfter=4,
        )
        quote_style = ParagraphStyle(
            "Quote",
            parent=body,
            leftIndent=14,
            textColor=colors.grey,
            italic=True,
        )

        elements = []

        # ---------- Title block ----------
        elements.append(Paragraph(f"Research Report: {topic}", title_style))
        elements.append(
            Paragraph(
                f"<i>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</i>",
                body,
            )
        )
        elements.append(Spacer(1, 12))

        # ---------- Markdown parsing ----------
        lines = report.split("\n")
        in_code_block = False
        code_buffer: list[str] = []

        for raw_line in lines:
            line = raw_line.rstrip("\n")

            # Fenced code blocks ```...```
            if line.strip().startswith("```"):
                if not in_code_block:
                    in_code_block = True
                    code_buffer = []
                else:
                    # Closing fence
                    if code_buffer:
                        code_text = "\n".join(code_buffer)
                        elements.append(Preformatted(code_text, code_style))
                    in_code_block = False
                continue

            if in_code_block:
                code_buffer.append(line)
                continue

            # Blank line => spacing
            if not line.strip():
                elements.append(Spacer(1, 6))
                continue

            # Headings
            if line.startswith("### "):
                elements.append(Paragraph(line[4:].strip(), h3))
                continue
            if line.startswith("## "):
                elements.append(Paragraph(line[3:].strip(), h2))
                continue
            if line.startswith("# "):
                elements.append(Paragraph(line[2:].strip(), h1))
                continue

            # Blockquote
            if line.lstrip().startswith(">"):
                content = line.lstrip()[1:].lstrip()
                elements.append(Paragraph(content, quote_style))
                continue

            stripped = line.lstrip()

            # Bullets
            if stripped.startswith("- ") or stripped.startswith("* "):
                content = stripped[2:].strip()
                elements.append(Paragraph(f"• {content}", bullet))
                continue

            # Simple numbered list (1. 2. ...)
            if any(stripped.startswith(f"{i}. ") for i in range(1, 10)):
                elements.append(Paragraph(stripped, bullet))
                continue

            # Default paragraph
            elements.append(Paragraph(line, body))

        # If the report ended inside a code block
        if in_code_block and code_buffer:
            code_text = "\n".join(code_buffer)
            elements.append(Preformatted(code_text, code_style))

        # ---------- Build the PDF ----------
        doc.build(elements)
        return filepath

    except Exception as e:
        print(f"Error creating PDF: {e}")
        return None


# ============================================================================
# GRADIO INTERFACE
# ============================================================================

theme = Soft(
    primary_hue="indigo",
    secondary_hue="blue",
)

with gr.Blocks(
    title="Deep Research Agent",
) as demo:
    latest_report = gr.State({"report": "", "topic": ""})

    # Global custom CSS - Mobile Responsive
    gr.HTML(
        """
<style>
/* Desktop styles */
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 1rem !important;
}

#app-title {
    text-align: left;
}

#app-title h1 {
    font-size: 2rem;
    margin-bottom: 0.5rem;
}

#app-subtitle {
    opacity: 0.9;
    font-size: 0.98rem;
}

.progress-box textarea {
    font-family: "JetBrains Mono", "Fira Code", monospace;
    font-size: 0.86rem;
}

.report-markdown {
    max-height: 650px;
    overflow-y: auto;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.4);
    padding: 0.75rem;
}

/* Mobile responsive styles */
@media (max-width: 768px) {
    .gradio-container {
        max-width: 100% !important;
        padding: 0.5rem !important;
    }
    
    #app-title h1 {
        font-size: 1.5rem !important;
        line-height: 1.3;
    }
    
    #app-subtitle {
        font-size: 0.85rem !important;
    }
    
    #app-subtitle p {
        margin: 0.5rem 0;
    }
    
    /* Stack columns vertically on mobile */
    .gradio-row {
        flex-direction: column !important;
    }
    
    /* Make text inputs more touch-friendly */
    textarea, input[type="text"] {
        font-size: 16px !important; /* Prevents zoom on iOS */
        min-height: 44px !important; /* Touch-friendly */
    }
    
    /* Make buttons full width and touch-friendly */
    button {
        width: 100% !important;
        min-height: 44px !important;
        font-size: 1rem !important;
        margin: 0.5rem 0 !important;
    }
    
    /* Adjust progress box for mobile */
    .progress-box textarea {
        font-size: 0.75rem !important;
        line-height: 1.4;
    }
    
    /* Adjust report markdown for mobile */
    .report-markdown {
        max-height: 400px !important;
        font-size: 0.9rem !important;
        padding: 0.5rem !important;
    }
    
    /* Make examples more compact */
    .gr-samples-table {
        font-size: 0.85rem !important;
    }
    
    /* Accordion spacing */
    .gr-accordion {
        margin: 0.5rem 0 !important;
    }
}

/* Tablet styles */
@media (min-width: 769px) and (max-width: 1024px) {
    .gradio-container {
        max-width: 95% !important;
        padding: 0.75rem !important;
    }
    
    #app-title h1 {
        font-size: 1.75rem;
    }
}

/* Ensure proper spacing on all devices */
.gr-box {
    margin-bottom: 1rem;
}
</style>
"""
    )

    # -------------------- HERO SECTION --------------------
    gr.Markdown(
        """
<div id="app-title">
  <h1>🕵️‍♂️ Deep Research Agent</h1>
</div>
<div id="app-subtitle">
  <p>
    Turn any topic into a structured, markdown research report.<br>
    The agent automatically breaks your topic into smart sub-questions, searches the web, and writes a clean report.
  </p>
</div>
""",
        elem_id="hero",
    )

    with gr.Row():
        # -------------------- LEFT COLUMN: INPUT & EXAMPLES --------------------
        with gr.Column(scale=3, min_width=320):
            topic_input = gr.Textbox(
                label="Research Topic",
                placeholder="e.g. The impact of AI agents on software development workflows",
                lines=2,
            )

            gr.Markdown(
                "#### 🔍 How detailed should the research be?\n"
                "Start simple. You can refine your topic after seeing the first report."
            )

            gr.Examples(
                examples=[
                    ["How AI agents will change customer support in the next 5 years"],
                    ["Best practices for using large language models in education"],
                    ["Ethical concerns around autonomous AI agents in finance"],
                    ["How to use AI for competitive market analysis"],
                    ["Impact of remote work on developer productivity"],
                ],
                inputs=topic_input,
                label="Try one of these topics",
            )

            submit_btn = gr.Button("🚀 Start Research", variant="primary")
            clear_btn = gr.ClearButton(
                components=[topic_input],
                value="🧹 Clear Topic",
                elem_id="clear-btn",
            )

        # -------------------- RIGHT COLUMN: OUTPUTS --------------------
        with gr.Column(scale=5):
            with gr.Tab("Progress"):
                sub_queries_output = gr.Textbox(
                    label="Live Research Progress",
                    lines=18,
                    max_lines=24,
                    interactive=False,
                    elem_classes=["progress-box"],
                    placeholder="You’ll see generated sub-questions, search status, and report progress here...",
                )

            with gr.Tab("Final Report"):
                report_output = gr.Markdown(
                    label="Research Report",
                    elem_classes=["report-markdown"],
                )

            with gr.Accordion("💡 Tips for best results", open=False):
                gr.Markdown(
                    """
- **Be specific:** Instead of *“AI”*, try *“Applications of AI agents in healthcare diagnostics”*.
- **Ask for a perspective:** e.g. *“From the point of view of a founder…”* or *“for non-technical readers”*.
- **Use constraints:** e.g. *“…with real-world case studies from 2023–2025”*.
- **Iterate:** If the first report is not perfect, refine your topic and run again.
"""
                )

    # -------------------- DOWNLOAD SECTION --------------------
    with gr.Row():
        download_btn = gr.Button("📥 Download PDF Report", variant="secondary")
        download_file = gr.File(label="Download PDF")

    gr.Markdown(
        """
---
<p style="text-align: center; font-size: 0.9rem; opacity: 0.7;">
Built with ❤️ using Gradio & intelligent research agents.
</p>
"""
    )

    # ========================================================================
    # EVENT HANDLERS
    # ========================================================================

    async def run_and_clear(topic: str):
        # Initial blank state to clear previous outputs & store topic
        yield "", "", "", {"report": "", "topic": topic}
        current_state = {"report": "", "topic": topic}
        async for sub_queries, report in run_research(topic):
            current_state["report"] = report
            # Keep input as-is, update progress & report, update state
            yield topic, sub_queries, report, current_state

    def download_handler(state):
        if not state or not state.get("report"):
            gr.Warning("No report available to download. Run a topic first.")
            return None
        filepath = create_pdf_file(state["report"], state.get("topic", "Research"))
        if filepath:
            gr.Info("Report ready for download as PDF!")
            return filepath
        else:
            gr.Warning("Failed to create PDF file.")
            return None

    submit_btn.click(
        fn=run_and_clear,
        inputs=[topic_input],
        outputs=[topic_input, sub_queries_output, report_output, latest_report],
    )
    topic_input.submit(
        fn=run_and_clear,
        inputs=[topic_input],
        outputs=[topic_input, sub_queries_output, report_output, latest_report],
    )
    download_btn.click(
        fn=download_handler,
        inputs=[latest_report],
        outputs=[download_file],
    )


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    demo.launch(inbrowser=True, share=False, show_error=True, theme=theme)