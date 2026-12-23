"""Ekspor riwayat prediksi ke format CSV dan PDF (reportlab)."""
import csv
import io
from datetime import datetime
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_history_csv(rows: List[Dict[str, Any]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "ID",
            "Waktu Prediksi",
            "Model",
            "Kernel",
            "Parameter Input",
            "Kelas Prediksi",
            "Confidence (%)",
            "Rekomendasi",
        ]
    )
    for r in rows:
        params_str = "; ".join(f"{k}={v}" for k, v in r["input_parameters"].items())
        writer.writerow(
            [
                r["id"],
                r["created_at"],
                r["model_type"],
                r["kernel"],
                params_str,
                r["predicted_class"],
                f"{r['confidence_score'] * 100:.2f}",
                r["rekomendasi"],
            ]
        )
    return buffer.getvalue().encode("utf-8-sig")


def export_history_pdf(rows: List[Dict[str, Any]]) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    styles = getSampleStyleSheet()
    elements: List[Any] = [
        Paragraph("Laporan Riwayat Prediksi Kekuatan Sambungan Las Listrik (SVM)", styles["Title"]),
        Paragraph(
            f"Dicetak pada: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')} | Total catatan: {len(rows)}",
            styles["Normal"],
        ),
        Spacer(1, 8),
    ]

    table_data = [["ID", "Waktu", "Model", "Parameter Pengelasan", "Hasil Kelas", "Keyakinan", "Rekomendasi"]]
    for r in rows:
        params_str = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r["input_parameters"].items())
        table_data.append(
            [
                str(r["id"]),
                str(r["created_at"]),
                f"{r['model_type']}\n({r['kernel']})",
                Paragraph(params_str, styles["BodyText"]),
                str(r["predicted_class"]),
                f"{r['confidence_score'] * 100:.1f}%",
                Paragraph(r["rekomendasi"] or "-", styles["BodyText"]),
            ]
        )

    table = Table(table_data, colWidths=[12 * mm, 32 * mm, 28 * mm, 66 * mm, 24 * mm, 20 * mm, 90 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (4, 0), (5, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.append(table)
    doc.build(elements)
    return buffer.getvalue()
