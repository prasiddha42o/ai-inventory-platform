"""FR-REP-01: export forecast/recommendation data as CSV, Excel, or a PDF summary."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date
from xml.sax.saxutils import escape


@dataclass
class ForecastRow:
    forecast_date: date
    predicted_quantity: float
    model_used: str
    confidence_lower: float | None = None
    confidence_upper: float | None = None


@dataclass
class RecommendationSummary:
    product_name: str
    sku: str
    current_stock: int
    safety_stock: int
    reorder_point: int
    recommended_purchase_qty: int
    urgency_status: str


def export_forecast_csv(rows: list[ForecastRow]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["forecast_date", "predicted_quantity", "confidence_lower", "confidence_upper", "model_used"])
    for row in rows:
        writer.writerow(
            [
                row.forecast_date.isoformat(), row.predicted_quantity,
                row.confidence_lower, row.confidence_upper, row.model_used,
            ]
        )
    return buffer.getvalue().encode("utf-8")


def export_forecast_excel(rows: list[ForecastRow], recommendation: RecommendationSummary | None = None) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()

    forecast_sheet = wb.active
    forecast_sheet.title = "Forecast"
    forecast_sheet.append(["Date", "Predicted Quantity", "Lower Bound", "Upper Bound", "Model"])
    for row in rows:
        forecast_sheet.append(
            [
                row.forecast_date.isoformat(), row.predicted_quantity,
                row.confidence_lower, row.confidence_upper, row.model_used,
            ]
        )
    for column_cells in forecast_sheet.columns:
        forecast_sheet.column_dimensions[column_cells[0].column_letter].width = 20

    if recommendation is not None:
        rec_sheet = wb.create_sheet("Recommendation")
        rec_sheet.append(["Field", "Value"])
        rec_sheet.append(["Product", None])
        rec_sheet.append(["SKU", None])
        # free text: forced to string so a name like "=1+1" isn't run as a formula
        for cell, text in (("B2", recommendation.product_name), ("B3", recommendation.sku)):
            rec_sheet[cell] = text
            rec_sheet[cell].data_type = "s"
        rec_sheet.append(["Current Stock", recommendation.current_stock])
        rec_sheet.append(["Safety Stock", recommendation.safety_stock])
        rec_sheet.append(["Reorder Point", recommendation.reorder_point])
        rec_sheet.append(["Recommended Purchase Qty", recommendation.recommended_purchase_qty])
        rec_sheet.append(["Urgency Status", recommendation.urgency_status])
        rec_sheet.column_dimensions["A"].width = 26
        rec_sheet.column_dimensions["B"].width = 20

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def export_summary_pdf(recommendation: RecommendationSummary, rows: list[ForecastRow]) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph(f"Inventory Forecast Summary — {escape(recommendation.product_name)} ({escape(recommendation.sku)})", styles["Title"]),
        Spacer(1, 0.2 * inch),
        Paragraph(f"Urgency: <b>{recommendation.urgency_status}</b>", styles["Normal"]),
        Spacer(1, 0.15 * inch),
    ]

    summary_table_data = [
        ["Current Stock", recommendation.current_stock],
        ["Safety Stock", recommendation.safety_stock],
        ["Reorder Point", recommendation.reorder_point],
        ["Recommended Purchase Qty", recommendation.recommended_purchase_qty],
    ]
    summary_table = Table(summary_table_data, colWidths=[3 * inch, 2 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 0.3 * inch))

    if rows:
        story.append(Paragraph("Forecast Horizon", styles["Heading2"]))
        forecast_data = [["Date", "Predicted Qty", "Model"]] + [
            [r.forecast_date.isoformat(), str(r.predicted_quantity), r.model_used] for r in rows
        ]
        forecast_table = Table(forecast_data, colWidths=[2 * inch, 2 * inch, 2 * inch])
        forecast_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        )
        story.append(forecast_table)

    doc.build(story)
    return buffer.getvalue()
