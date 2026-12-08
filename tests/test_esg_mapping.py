
from extraction.pdf_extractor import extract_pdf_text
from agents.esg_extraction_agent import extract_esg_information
from agents.esg_mapping_agent import map_esg_records


# Read the sample PDF
pdf_result = extract_pdf_text(
    "data/documents/sample_esg_sustainability_test_report.pdf"
)

# Extract ESG records
records = extract_esg_information(
    pdf_result["extracted_text"],
    pdf_result["page_evidence"]
)

# Map ESG records
result = map_esg_records(records)

print("Total records:", result["total_records"])
print("Mapped records:", result["mapped_records"])
print("Unmapped records:", result["unmapped_records"])

print("\nMapping Results:")

for record in result["mapping_results"]:

    print(
        record["indicator_name"],
        "|",
        record["esg_pillar"],
        "|",
        record["value"],
        record["unit"],
        "|",
        record["mapping_status"]
    )
