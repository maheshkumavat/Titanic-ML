import os
from datetime import datetime
import pandas as pd


class ReportGenerator:
    def __init__(self, output_dir="outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _base_styles(self):
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        styles = getSampleStyleSheet()
        title = ParagraphStyle("RTitle", parent=styles["Title"], fontSize=22,
                               textColor=colors.HexColor("#2c3e50"), spaceAfter=6)
        subtitle = ParagraphStyle("RSubtitle", parent=styles["Normal"], fontSize=12,
                                  textColor=colors.HexColor("#7f8c8d"), spaceAfter=16)
        heading = ParagraphStyle("RHeading", parent=styles["Heading2"], fontSize=14,
                                 textColor=colors.HexColor("#2980b9"),
                                 spaceBefore=14, spaceAfter=8)
        return styles, title, subtitle, heading

    def _table_style(self, header_color):
        from reportlab.lib import colors
        from reportlab.platypus import TableStyle
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 11),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ecf0f1"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bdc3c7")),
            ("PADDING", (0, 0), (-1, -1), 8),
        ])

    def generate_evaluation_report(self, model_name, metrics, comparison_df):
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, HRFlowable)
        from reportlab.lib.units import inch

        path = os.path.join(self.output_dir, "model_evaluation_report.pdf")
        doc = SimpleDocTemplate(path, pagesize=letter,
                                topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                                leftMargin=inch, rightMargin=inch)
        styles, title_s, sub_s, h2_s = self._base_styles()

        story = [
            Paragraph("Titanic Survival Prediction System", title_s),
            Paragraph("Model Evaluation Report", sub_s),
            Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
            Spacer(1, 0.15 * inch),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#2980b9")),
            Spacer(1, 0.2 * inch),
            Paragraph(f"Best Model: {model_name}", h2_s),
        ]

        m_data = [["Metric", "Score"]] + [[k, f"{v:.4f}"] for k, v in metrics.items()]
        m_table = Table(m_data, colWidths=[3 * inch, 2.5 * inch])
        m_table.setStyle(self._table_style("#2980b9"))
        story.append(m_table)

        if comparison_df is not None and len(comparison_df) > 0:
            story.append(Spacer(1, 0.25 * inch))
            h2_green = Paragraph("Model Comparison Table", h2_s)
            story.append(h2_green)
            c_data = [list(comparison_df.columns)] + [list(row) for _, row in comparison_df.iterrows()]
            c_table = Table(c_data, colWidths=[2.8 * inch, 1.5 * inch, 1.5 * inch])
            c_table.setStyle(self._table_style("#27ae60"))
            story.append(c_table)

        doc.build(story)
        return path

    def generate_prediction_report(self, submission_df, model_name, metrics):
        from reportlab.lib.pagesizes import letter
        from reportlab.lib import colors
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, HRFlowable)
        from reportlab.lib.units import inch

        path = os.path.join(self.output_dir, "prediction_report.pdf")
        doc = SimpleDocTemplate(path, pagesize=letter,
                                topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                                leftMargin=inch, rightMargin=inch)
        styles, title_s, sub_s, h2_s = self._base_styles()

        total = len(submission_df)
        survived = int(submission_df["Survived"].sum())
        not_survived = total - survived

        story = [
            Paragraph("Titanic Survival Prediction System", title_s),
            Paragraph("Prediction Summary Report", sub_s),
            Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles["Normal"]),
            Spacer(1, 0.15 * inch),
            HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#8e44ad")),
            Spacer(1, 0.2 * inch),
            Paragraph("Summary Statistics", h2_s),
        ]

        summary_data = [
            ["Metric", "Value"],
            ["Total Passengers", str(total)],
            ["Predicted Survived", f"{survived}  ({survived / total * 100:.1f}%)"],
            ["Predicted Not Survived", f"{not_survived}  ({not_survived / total * 100:.1f}%)"],
            ["Model Used", model_name],
            ["Model Accuracy", f"{metrics.get('Accuracy', 0):.4f}"],
            ["Model F1 Score", f"{metrics.get('F1 Score', 0):.4f}"],
        ]
        s_table = Table(summary_data, colWidths=[3 * inch, 3.5 * inch])
        s_table.setStyle(self._table_style("#8e44ad"))
        story.append(s_table)

        preview = submission_df.head(20)
        story.append(Spacer(1, 0.25 * inch))
        story.append(Paragraph("Sample Predictions (First 20 Passengers)", h2_s))
        p_data = [list(preview.columns)] + [[str(v) for v in row] for _, row in preview.iterrows()]
        col_w = [1.2 * inch] * len(preview.columns)
        p_table = Table(p_data, colWidths=col_w)
        p_table.setStyle(self._table_style("#2980b9"))
        story.append(p_table)

        doc.build(story)
        return path
