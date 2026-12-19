"""Generate the three placeholder PDFs in sample_docs/.

These are short, made-up but plain factual documents so the pipeline runs out of
the box. Replace them with your own PDFs - or keep them as a demo set.

Run:  python scripts/make_sample_pdfs.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT_DIR = Path(__file__).resolve().parent.parent / "sample_docs"

DOCUMENTS = [
    {
        "filename": "nimbus_cloud_handbook.pdf",
        "title": "Nimbus Cloud Employee Handbook",
        "subtitle": "Sample document - fictional company, written for this demo",
        "pages": [
            [
                ("About Nimbus Cloud", "h2"),
                ("Nimbus Cloud is a data engineering company founded in 2016. Its head office is in Chennai, "
                 "India, and it has a second office in Bengaluru. The company has about 240 employees.", "p"),
                ("Working hours and attendance", "h2"),
                ("Standard working hours are 09:30 to 18:30 India Standard Time, Monday to Friday. Employees "
                 "follow a hybrid model and must be in the office at least three days a week. Core hours, when "
                 "everyone is expected to be reachable, are 11:00 to 16:00.", "p"),
                ("Remote work from another city needs manager approval and is limited to ten working days a "
                 "year. The office is closed on public holidays notified by the state government.", "p"),
            ],
            [
                ("Leave policy", "h2"),
                ("Every employee gets 24 days of annual leave and 12 days of sick leave per calendar year. "
                 "Annual leave accrues monthly and a maximum of five unused annual leave days may be carried "
                 "forward into the next year. Sick leave does not carry forward.", "p"),
                ("Leave requests longer than three working days must be raised at least two weeks in advance. "
                 "Unplanned absence must be reported to the reporting manager before 10:00 on the same day.", "p"),
                ("Joining, probation and exit", "h2"),
                ("New employees serve a probation period of six months. The notice period for confirmed "
                 "employees is 60 days, and 30 days during probation. Full and final settlement is processed "
                 "within 45 days of the last working day.", "p"),
            ],
            [
                ("On-call and incident response", "h2"),
                ("The on-call rotation runs for one week and starts on Monday at 10:00. A P1 incident must be "
                 "acknowledged within 10 minutes of the page. If the primary on-call engineer does not "
                 "acknowledge within 15 minutes, the alert escalates automatically to the secondary engineer "
                 "and then to the engineering manager.", "p"),
                ("Every P1 incident needs a written review within three working days. The review records the "
                 "timeline, the root cause and the follow-up actions with owners.", "p"),
                ("Security and expenses", "h2"),
                ("Connecting from outside the office requires the company VPN. Laptops must have disk "
                 "encryption enabled, and company data may not be copied to personal devices. Expense claims "
                 "must be submitted within 21 days of the spend. During travel, meals are capped at 1200 rupees "
                 "per day and flights shorter than six hours are booked in economy class.", "p"),
            ],
        ],
    },
    {
        "filename": "atlas_pipeline_notes.pdf",
        "title": "Atlas Data Pipeline - Engineering Notes",
        "subtitle": "Sample document - fictional system, written for this demo",
        "pages": [
            [
                ("What the pipeline does", "h2"),
                ("Atlas ingests daily transaction files from partners and loads them into the reporting "
                 "database. Partners drop CSV files into the S3 landing bucket. An EventBridge rule fires when "
                 "a new object arrives, a Lambda function validates the file schema and moves it to the "
                 "processing prefix, and an AWS Glue job written in PySpark transforms the records and loads "
                 "them into an RDS PostgreSQL instance.", "p"),
                ("Data retention", "h2"),
                ("Raw files stay in S3 for 90 days and are then deleted by a lifecycle rule. Curated tables in "
                 "the reporting database are kept for three years. The Glue scripts and their versions are "
                 "stored in a separate code repository and deployed through a CI job.", "p"),
            ],
            [
                ("Schedule and retries", "h2"),
                ("The batch runs every 6 hours, at 00:00, 06:00, 12:00 and 18:00 UTC. A failed run is retried "
                 "four times with exponential backoff that starts at 30 seconds and doubles each attempt, "
                 "capped at 8 minutes per wait. If all retries fail the run is marked failed and the on-call "
                 "engineer is paged.", "p"),
                ("Service level and alerting", "h2"),
                ("The agreed service level agreement (SLA) is a 99.5 percent monthly success rate for scheduled "
                 "runs. An alert fires when the "
                 "error rate inside a single run goes above 2 percent of records, or when a run takes longer "
                 "than 45 minutes. Alerts go to the data platform Slack channel; P1 alerts also open a "
                 "PagerDuty incident.", "p"),
            ],
            [
                ("Known issues", "h2"),
                ("The Glue job runs out of memory on files larger than 2 GB. The workaround is to split the file "
                 "before processing, and the permanent fix is to enable grouping in the Glue job.", "p"),
                ("When a partner resends a file, duplicate records appear in the reporting table. The pipeline "
                 "deduplicates on transaction_id, but a resend inside the same six hour window can still create "
                 "two versions of a row until the next compaction job runs.", "p"),
                ("Cost and ownership", "h2"),
                ("The pipeline costs about 120 US dollars a month: Glue and Lambda make up most of it, RDS "
                 "storage is the rest. The Data Platform team owns the pipeline. The runbook, the dashboard and "
                 "the escalation list are linked from the team page.", "p"),
            ],
        ],
    },
    {
        "filename": "rooftop_solar_faq.pdf",
        "title": "Rooftop Solar Panels: A Plain FAQ",
        "subtitle": "Sample document - general facts, written for this demo",
        "pages": [
            [
                ("How do solar panels make electricity?", "h2"),
                ("A solar panel is made of photovoltaic cells. Sunlight knocks electrons loose in the silicon, "
                 "which produces direct current (DC). An inverter converts that DC into alternating current (AC) "
                 "for home appliances or for export to the grid.", "p"),
                ("Efficiency and life", "h2"),
                ("Most rooftop panels sold today have an efficiency between 18 and 22 percent, which means they "
                 "convert that share of the sunlight hitting them into electricity. A performance warranty "
                 "typically guarantees at least 80 percent of the original output after 25 years. Panels "
                 "usually keep working for 25 to 30 years.", "p"),
            ],
            [
                ("How much power does a rooftop system make?", "h2"),
                ("In India, one kilowatt of rooftop solar generates about 4 units (kilowatt hours) per day on "
                 "average across the year, more in summer and less during the monsoon. A 3 kilowatt system "
                 "therefore produces roughly 12 units a day.", "p"),
                ("Space and cost", "h2"),
                ("A 3 kilowatt system needs about 300 square feet of shadow-free roof area. Residential systems "
                 "up to 3 kilowatt attract a subsidy of 78,000 rupees under the sample scheme numbers used in "
                 "this document. Typical payback in Tamil Nadu is 5 to 7 years at current tariffs.", "p"),
            ],
            [
                ("Maintenance", "h2"),
                ("Panels need cleaning every 2 to 3 weeks in dusty months; rain alone does not clear dust. The "
                 "inverter is the part most likely to fail and is usually replaced once every 8 to 12 years. "
                 "Cabling and earthing should be checked once a year by the installer.", "p"),
                ("Net metering", "h2"),
                ("With net metering, surplus units exported to the grid are credited against night-time "
                 "consumption through a bi-directional meter. The application goes to the local distribution "
                 "company, which approves the sanctioned load before installation. Most inverters include a "
                 "monitoring app that shows daily and lifetime generation.", "p"),
            ],
        ],
    },
]


def build(document: dict) -> Path:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=18, leading=22, spaceAfter=6)
    subtitle_style = ParagraphStyle("SubX", parent=styles["Normal"], fontSize=9, textColor="#666666", spaceAfter=14)
    h2_style = ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("BodyX", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=8)

    out_path = OUT_DIR / document["filename"]
    story = [Paragraph(document["title"], title_style), Paragraph(document["subtitle"], subtitle_style)]
    for page_index, page in enumerate(document["pages"]):
        if page_index:
            story.append(PageBreak())
        for text, kind in page:
            story.append(Paragraph(text, h2_style if kind == "h2" else body_style))
        story.append(Spacer(1, 0.4 * cm))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.0 * cm,
        bottomMargin=2.0 * cm,
        title=document["title"],
        author="ask-my-documents-agent sample",
    )
    doc.build(story)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for document in DOCUMENTS:
        path = build(document)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
