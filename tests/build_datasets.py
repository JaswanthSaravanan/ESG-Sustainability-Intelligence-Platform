"""Builds the 360-question multi-framework benchmark, 1,000-question stress test,
and multi-format (Excel merged/hidden/formulas, Word, Scanned PDF) verification fixtures.
"""

import csv
import json
from pathlib import Path

import openpyxl
import pymupdf
from docx import Document
from PIL import Image, ImageDraw

BASE_DIR = Path(__file__).resolve().parent.parent
Q_DIR = BASE_DIR / "data" / "questionnaires"
FIXTURE_DIR = BASE_DIR / "data" / "documents" / "fixtures"


QUESTION_TEMPLATES = [
    ("ENV-EMISSIONS-001", "Environmental", "GHG Protocol Scope 1 / GRI 305-1", "tonnes CO2e", [
        "What were the organization's total Scope 1 direct greenhouse gas emissions during the reporting year?",
        "Provide total direct (Scope 1) GHG emissions from stationary and mobile fuel combustion.",
        "Disclose absolute Scope 1 CO2e emissions across operational boundaries.",
        "Report gross direct Scope 1 carbon emissions in metric tonnes CO2 equivalent.",
        "State total Scope 1 emissions included in the statutory climate disclosure.",
        "What is the verified Scope 1 direct emissions figure for the reporting period?",
        "Indicate direct GHG emissions falling under Scope 1 boundary.",
        "Provide Scope 1 emissions reported under BRSR Principle 6 / IFRS S2.",
        "Specify annual Scope 1 greenhouse gas footprint across owned facilities.",
        "Report direct emissions from owned or controlled sources (Scope 1).",
        "How many tonnes of CO2e were emitted directly via Scope 1 activities?",
        "Provide absolute Scope 1 GHG inventory total for the fiscal year.",
        "Disclose Scope 1 emissions subject to operational control boundary.",
        "State Scope 1 emissions figure verified against source energy/fuel logs.",
        "What are the gross Scope 1 GHG emissions reported prior to offsets?",
        "Enter total Scope 1 direct emissions under ESRS E1-6.",
        "Provide Scope 1 GHG total for inclusion in investor ESG rating response.",
        "Specify Scope 1 direct CO2e emissions used for intensity denominator calculation.",
    ]),
    ("ENV-EMISSIONS-002", "Environmental", "GHG Protocol Scope 2 Location / GRI 305-2", "tonnes CO2e", [
        "What are the organization's Scope 2 location-based indirect GHG emissions?",
        "Disclose Scope 2 emissions calculated using grid-average location-based emission factors.",
        "Provide indirect emissions from purchased electricity under the location-based method.",
        "Report total Scope 2 location-based CO2e footprint for the reporting year.",
        "State gross Scope 2 emissions using regional electricity grid factors.",
        "What is the location-based Scope 2 GHG emission figure reported under IFRS S2?",
        "Specify Scope 2 location-based indirect energy emissions across facilities.",
        "How much Scope 2 CO2e was emitted from grid electricity (location-based)?",
        "Report Scope 2 location-based figure required for GHG Protocol dual reporting.",
        "Provide location-based Scope 2 emissions under GRI 305-2(a).",
        "Disclose indirect purchased energy emissions (Scope 2 location-based).",
        "State Scope 2 location-based GHG total in metric tonnes CO2e.",
        "Indicate annual Scope 2 emissions before contractual renewable adjustments.",
        "Provide location-based Scope 2 emissions used in consolidated inventory.",
        "Report Scope 2 location-based emissions for BRSR Principle 6.",
        "What is the facility/consolidated Scope 2 location-based GHG disclosure?",
        "Disclose Scope 2 emissions calculated from grid electricity MWh.",
        "Provide verified Scope 2 location-based greenhouse gas total.",
    ]),
    ("ENV-EMISSIONS-002M", "Environmental", "GHG Protocol Scope 2 Market / ESRS E1-6", "tonnes CO2e", [
        "What are the organization's Scope 2 market-based indirect GHG emissions?",
        "Disclose Scope 2 emissions calculated using contractual instruments (RECs, PPAs, supplier factors).",
        "Provide Scope 2 market-based CO2e emissions after renewable electricity procurement.",
        "Report net Scope 2 market-based GHG emissions under GHG Protocol Scope 2 Guidance.",
        "State Scope 2 market-based emissions for GRI 305-2(b) compliance.",
        "Indicate indirect electricity emissions using the market-based accounting method.",
        "What is the market-based Scope 2 total in tonnes CO2e?",
        "Disclose market-based Scope 2 figure reflecting renewable energy certificates.",
        "Provide Scope 2 market-based indirect emissions under ESRS E1-6.",
        "Report market-based Scope 2 emissions for dual-reporting completeness.",
        "Specify contractual market-based Scope 2 GHG emissions.",
        "How many tonnes CO2e were reported under Scope 2 market-based accounting?",
        "State Scope 2 market-based emissions after accounting for zero-emission PPAs.",
        "Disclose market-based Scope 2 carbon footprint across operations.",
        "Provide market-based Scope 2 figure used in total market-based GHG summation.",
        "Report Scope 2 market-based emissions for ISSB IFRS S2.",
        "Indicate market-based indirect emissions from imported power/heat.",
        "What is the market-based Scope 2 GHG metric for the reporting period?",
    ]),
    ("ENV-EMISSIONS-003", "Environmental", "GHG Protocol Scope 3 / IFRS S2-29", "tonnes CO2e", [
        "What were the organization's total Scope 3 value chain GHG emissions?",
        "Disclose indirect upstream and downstream Scope 3 carbon emissions.",
        "Provide total Scope 3 emissions in metric tonnes CO2e.",
        "Report Scope 3 value-chain greenhouse gas footprint under GRI 305-3.",
        "State absolute Scope 3 GHG emissions across relevant value chain categories.",
        "What is the reported Scope 3 emission total for the fiscal year?",
        "Disclose Scope 3 indirect emissions included in IFRS S2 climate disclosures.",
        "Specify total Scope 3 CO2e across purchased goods, travel, and use of products.",
        "Provide Scope 3 greenhouse gas emissions for BRSR Leadership Indicator 2.",
        "Indicate annual Scope 3 emissions across upstream and downstream operations.",
        "Report total Scope 3 GHG inventory in tonnes CO2e.",
        "How much Scope 3 CO2e was reported across the corporate value chain?",
        "State Scope 3 emissions figure tracked under ESRS E1-6.",
        "Disclose Scope 3 indirect GHG emissions prior to supplier reductions.",
        "Provide Scope 3 value chain carbon total for CDP / investor questionnaire.",
        "What is the verified or reported Scope 3 emissions total?",
        "Specify Scope 3 emissions summed into total corporate GHG footprint.",
        "Report Scope 3 GHG emissions for the annual reporting period.",
    ]),
    ("ENV-ENERGY-001", "Environmental", "GRI 302-1 / BRSR P6-E1", "MWh", [
        "What was total electricity consumption across operations during the reporting year?",
        "Provide total purchased electricity consumed in MWh (or normalized energy units).",
        "Disclose grid and purchased electricity usage across facilities.",
        "Report annual electricity consumption under GRI 302-1.",
        "State total electricity consumed for BRSR Principle 6 Essential Indicator 1.",
        "How many megawatt-hours (MWh) of electricity were consumed?",
        "Specify organizational electricity consumption for the reporting period.",
        "Provide purchased electricity volume used in Scope 2 calculations.",
        "Disclose total electrical power consumption across reporting boundaries.",
        "Report annual operational electricity demand in MWh.",
        "What is the verified electricity consumption figure for the company?",
        "Indicate electricity consumption used for renewable energy share calculation.",
        "State total electricity consumed across plants, offices, and data centers.",
        "Provide electricity usage disclosure for ESRS E1-5 energy mix.",
        "Report grid electricity consumption before on-site generation offsets.",
        "Disclose total electricity purchased from utility providers.",
        "Specify annual electricity consumption in normalized MWh.",
        "How much electricity did the organization consume in the reporting year?",
    ]),
    ("ENV-ENERGY-002", "Environmental", "GRI 302-1 / ESRS E1-5", "MWh", [
        "What was the total renewable energy consumption during the reporting year?",
        "Disclose total energy consumed from solar, wind, hydro, and other renewable sources.",
        "Provide renewable electricity and clean energy consumption in MWh.",
        "Report annual renewable energy usage under ESRS E1-5.",
        "State total renewable power procured or generated on-site.",
        "How many MWh of renewable energy were consumed across facilities?",
        "Specify clean/green energy consumption for the fiscal reporting period.",
        "Provide renewable energy consumption used to calculate renewable share %.",
        "Disclose total energy from renewable sources under BRSR Principle 6.",
        "Report verified renewable electricity consumption (PPAs, I-RECs, rooftop solar).",
        "What is the organization's annual renewable energy intake in MWh?",
        "Indicate renewable energy consumption supporting Scope 2 decarbonization.",
        "State total renewable energy volume reported in sustainability disclosures.",
        "Provide solar and wind energy consumption total for the period.",
        "Disclose renewable power usage across global or plant operations.",
        "Report renewable energy MWh included in IFRS S2 transition metrics.",
        "Specify renewable energy consumed during the reporting cycle.",
        "How much green/clean electricity did the company consume?",
    ]),
    ("ENV-WATER-001", "Environmental", "GRI 303-5 / BRSR P6-E3", "kilolitres", [
        "What was the organization's total net water consumption during the reporting year?",
        "Disclose total water consumed across operations in kilolitres or cubic meters.",
        "Provide net water consumption (withdrawal minus discharge) under GRI 303-5.",
        "Report annual water consumption for BRSR Principle 6 Essential Indicator 3.",
        "State total operational water usage in kilolitres.",
        "How many kilolitres of water were consumed in the reporting period?",
        "Specify corporate water consumption across manufacturing or office sites.",
        "Provide total water consumption figure for ESRS E3-4.",
        "Disclose freshwater/total water consumed during the fiscal year.",
        "Report net water consumption in normalized kilolitres.",
        "What is the verified water consumption disclosure for the company?",
        "Indicate water consumption across reporting boundaries.",
        "State total water consumed in operations during the reporting year.",
        "Provide water usage figure for sustainability benchmarking.",
        "Report water consumption metric for annual ESG questionnaire.",
        "Disclose net water consumption across active facilities.",
        "Specify annual water consumption volume in m3 / kilolitres.",
        "How much water was consumed by company operations?",
    ]),
    ("ENV-WATER-002", "Environmental", "GRI 303-3 / BRSR P6-E3", "kilolitres", [
        "What was total water withdrawal across all sources during the reporting year?",
        "Disclose total water withdrawn (municipal, groundwater, surface) in kilolitres.",
        "Provide total water intake/withdrawal under GRI 303-3.",
        "Report annual water withdrawal for BRSR Principle 6.",
        "State total volume of water withdrawn across reporting facilities.",
        "How many kilolitres of water were withdrawn from all sources?",
        "Specify freshwater and third-party water withdrawal volume.",
        "Provide total water withdrawal metric for ESRS E3-4.",
        "Disclose gross water withdrawal prior to recycling or discharge.",
        "Report annual water withdrawal in normalized kilolitres (m3).",
        "What is the company's reported water withdrawal figure?",
        "Indicate total water withdrawn for operational use.",
        "State water withdrawal volume across plants and campuses.",
        "Provide total water intake disclosure for water stress assessment.",
        "Report water withdrawal volume in the reporting cycle.",
        "Disclose total water withdrawn from municipal and natural sources.",
        "Specify total water withdrawal figure in kilolitres.",
        "How much water was withdrawn by the organization?",
    ]),
    ("ENV-WASTE-001", "Environmental", "GRI 306-3 / BRSR P6-E9", "tonnes", [
        "What was the total weight of waste generated during the reporting year?",
        "Disclose total solid and hazardous waste generated in metric tonnes.",
        "Provide total waste generation figure under GRI 306-3.",
        "Report annual waste generated for BRSR Principle 6 Essential Indicator 9.",
        "State total operational waste generated in tonnes.",
        "How many tonnes of waste were generated across facilities?",
        "Specify corporate waste generation volume for ESRS E5-5.",
        "Provide total waste generated prior to recycling or recovery.",
        "Disclose total waste footprint during the reporting period.",
        "Report annual waste generation in metric tonnes.",
        "What is the verified waste generated figure for the organization?",
        "Indicate total waste produced across operations.",
        "State total weight of waste generated in the fiscal year.",
        "Provide waste generated metric used to compute recycling rate.",
        "Report total non-hazardous and hazardous waste generated.",
        "Disclose aggregate waste generation in tonnes.",
        "Specify annual waste generated across business units.",
        "How much waste was generated by the company?",
    ]),
    ("ENV-WASTE-002", "Environmental", "GRI 306-4 / ESRS E5-5", "tonnes", [
        "What was the total weight of waste recycled or diverted from disposal?",
        "Disclose total recycled and recovered waste in metric tonnes.",
        "Provide waste diverted from landfill via recycling under GRI 306-4.",
        "Report annual recycled waste for BRSR Principle 6.",
        "State total tonnage of waste recycled or reused.",
        "How many tonnes of waste were recycled during the reporting year?",
        "Specify waste diverted from disposal across reporting sites.",
        "Provide recycled waste volume for ESRS E5-5 circularity metrics.",
        "Disclose total waste recovered, recycled, or composted in tonnes.",
        "Report annual recycled waste tonnage in metric tonnes.",
        "What is the company's reported recycled waste volume?",
        "Indicate waste sent for recycling or material recovery.",
        "State total recycled waste tonnage for the reporting period.",
        "Provide recycled waste figure used in waste recycling rate calculation.",
        "Report total waste recycled across operations.",
        "Disclose waste diverted from incineration/landfill in tonnes.",
        "Specify annual recycled waste weight in metric tonnes.",
        "How much waste did the organization recycle?",
    ]),
    ("CALC-KPI", "Environmental", "GHG Protocol / BRSR / IFRS S2", "tonnes CO2e", [
        "What are the total combined Scope 1, Scope 2, and Scope 3 emissions (location-based)?",
        "Provide total gross greenhouse gas emissions across Scopes 1, 2, and 3.",
        "Report total carbon footprint summing direct and indirect value-chain emissions.",
        "Disclose combined GHG inventory total (Scope 1 + 2 + 3) in tonnes CO2e.",
        "What is the renewable energy share percentage of total electricity/energy consumed?",
        "Calculate the percentage of total energy/electricity sourced from renewable energy.",
        "What is the organization's waste recycling rate percentage?",
        "Provide the percentage of generated waste that was recycled or diverted.",
        "Disclose deterministic total GHG emissions calculated from Scope 1, 2, and 3.",
        "Report consolidated GHG inventory total using location-based Scope 2.",
        "Provide calculated renewable energy percentage share.",
        "State calculated waste diversion/recycling rate (%).",
        "Report total GHG emissions across all three scopes in tonnes CO2e.",
        "What is the combined carbon footprint (Scopes 1+2+3)?",
        "Calculate total greenhouse gas footprint from verified scope disclosures.",
        "Provide renewable energy share % derived from renewable and total electricity MWh.",
        "Disclose waste recycling rate % derived from recycled vs generated waste.",
        "Report aggregate Scope 1, 2, and 3 emissions total.",
    ]),
    ("SOC-WORKFORCE-001", "Social", "GRI 2-7 / BRSR Sec A-20", "employees", [
        "What is the total number of permanent/full-time employees in the workforce?",
        "Disclose total employee headcount as of the end of the reporting year.",
        "Provide total workforce size under GRI 2-7.",
        "Report total permanent employees for BRSR Section A.",
        "State global employee headcount in FTE / employees.",
        "How many total employees worked at the organization during the period?",
        "Specify total own workforce headcount under ESRS S1-6.",
        "Provide total employee count used in emissions-per-employee intensity KPI.",
        "Disclose total headcount across operational regions.",
        "Report total workforce size at year-end.",
        "What is the reported total employee headcount?",
        "Indicate full-time employee count for social sustainability reporting.",
        "State total number of employees in the consolidated entity.",
        "Provide workforce headcount disclosure.",
        "Report total permanent workforce figure.",
        "Disclose overall employee headcount.",
        "Specify total FTE / employees across operations.",
        "How many employees does the organization employ?",
    ]),
    ("SOC-DIVERSITY-001", "Social", "GRI 405-1 / ESRS S1-9", "%", [
        "What percentage of the total workforce identifies as women?",
        "Disclose women representation (%) across employees under GRI 405-1.",
        "Provide gender diversity percentage (female share of workforce).",
        "Report percentage of female employees for BRSR Section A.",
        "State women in workforce share (%) under ESRS S1-9.",
        "What is the share of women in the organization's workforce?",
        "Specify female workforce diversity percentage.",
        "Provide gender representation metric across employees.",
        "Disclose % women employees across total workforce.",
        "Report female participation rate in company workforce.",
        "What percentage of total employees are women?",
        "Indicate workforce gender diversity percentage.",
        "State female representation percentage in annual ESG disclosure.",
        "Provide diversity ratio of women in total headcount.",
        "Report share of female talent in the company.",
        "Disclose women in workforce (%) for social pillar assessment.",
        "Specify female employee percentage.",
        "How high is female representation in the workforce?",
    ]),
    ("SOC-SAFETY-001", "Social", "BRSR P3-E11 / GRI 403-9", "rate", [
        "What is the Lost Time Injury Frequency Rate (LTIFR) for employees?",
        "Disclose workplace Lost Time Injury Frequency Rate under GRI 403-9.",
        "Provide occupational health and safety LTIFR for BRSR Principle 3.",
        "Report recordable injury / LTIFR rate across operations.",
        "State Lost Time Injury Frequency Rate per million hours worked.",
        "What was the employee LTIFR during the reporting period?",
        "Specify workplace safety LTIFR under ESRS S1-14.",
        "Provide health & safety injury frequency metric.",
        "Disclose lost-time injury rate across manufacturing and offices.",
        "Report annual occupational LTIFR safety score.",
        "What is the reported LTIFR for the workforce?",
        "Indicate lost time injury frequency rate in safety disclosures.",
        "State LTIFR safety rate for the fiscal year.",
        "Provide workplace injury frequency rate.",
        "Report occupational safety LTIFR.",
        "Disclose employee LTIFR performance.",
        "Specify lost time injury frequency metric.",
        "What is the company's safety LTIFR?",
    ]),
    ("SOC-TRAINING-001", "Social", "GRI 404-1 / BRSR P3-E8", "hours", [
        "What were the total or average employee training hours during the reporting year?",
        "Disclose total learning and upskilling hours delivered under GRI 404-1.",
        "Provide employee training hours for BRSR Principle 3.",
        "Report annual workforce training hours under ESRS S1-13.",
        "State total employee training & development hours.",
        "How many training hours were completed by employees?",
        "Specify employee upskilling and safety training hours.",
        "Provide average or aggregate training hours per reporting cycle.",
        "Disclose workforce learning hours across the organization.",
        "Report annual training hours investment.",
        "What is the reported employee training hours figure?",
        "Indicate total employee learning hours.",
        "State training hours delivered to permanent workforce.",
        "Provide employee training hours metric.",
        "Report total hours of employee training.",
        "Disclose employee skill development hours.",
        "Specify workforce training hours.",
        "How many hours of training did employees complete?",
    ]),
    ("GOV-BOARD-001", "Governance", "GRI 2-9 / ESRS 2 GOV-1", "%", [
        "What percentage of the Board of Directors consists of independent directors?",
        "Disclose board independence percentage under GRI 2-9.",
        "Provide independent directors share (%) on the Board for governance review.",
        "Report board independence ratio under ESRS 2 GOV-1.",
        "State percentage of independent board members.",
        "What is the board independence percentage?",
        "Specify independent director representation on the Board.",
        "Provide governance oversight board independence %.",
        "Disclose share of independent directors overseeing ESG strategy.",
        "Report Board independence percentage for IFRS S2 governance.",
        "What proportion of the Board is independent?",
        "Indicate board independence level (%).",
        "State percentage of non-executive independent directors.",
        "Provide board independence metric.",
        "Report independent director share on Board.",
        "Disclose board independence %.",
        "Specify Board independence percentage.",
        "How independent is the Board of Directors (%)?",
    ]),
    ("GOV-ETHICS-001", "Governance", "BRSR P1-E4 / GRI 205-3", "count", [
        "How many confirmed incidents of corruption, bribery, or ethics violations occurred?",
        "Disclose number of confirmed anti-corruption or bribery incidents under GRI 205-3.",
        "Provide ethics and anti-corruption violation counts for BRSR Principle 1.",
        "Report confirmed incidents of corruption/bribery under ESRS G1-4.",
        "State count of substantiated ethics/bribery complaints.",
        "How many anti-corruption incidents were recorded in the reporting period?",
        "Specify confirmed bribery or corruption cases.",
        "Provide anti-corruption incident count.",
        "Disclose confirmed ethics & compliance breaches.",
        "Report number of corruption or bribery incidents.",
        "What is the count of confirmed anti-corruption violations?",
        "Indicate substantiated ethics/bribery incidents.",
        "State number of confirmed corruption cases.",
        "Provide ethics complaints / anti-corruption incidents count.",
        "Report anti-corruption breach count.",
        "Disclose confirmed corruption incidents.",
        "Specify anti-corruption incident count.",
        "How many bribery/corruption incidents occurred?",
    ]),
    # Extra unmapped/missing indicators to test accurate missing_disclosure handling (no hallucination!)
    ("MISSING-SCOPE3-CAT15", "Environmental", "IFRS S2 / PCAF", "tonnes CO2e", [
        "Disclose financed emissions (Scope 3 Category 15) across corporate investment portfolios.",
        "Provide internal carbon price per tonne CO2e applied to capital expenditure decisions.",
        "Report biodiversity-sensitive sites located within UNESCO World Heritage protected zones.",
        "Disclose Scope 3 Category 11 emissions from downstream sold products over product lifetime.",
        "Provide percentage of executive compensation directly linked to Scope 3 reduction milestones.",
        "State total plastic packaging recycled via closed-loop post-consumer collection programs.",
        "Disclose suppliers audited under SA8000 social accountability standard in Tier 2 supply chain.",
        "Report unadjusted median gender pay gap percentage across global engineering bands.",
        "Provide number of whistleblower retaliation claims substantiated by external ombudsman.",
        "Disclose climate Value-at-Risk (VaR) under NGFS Net Zero 2050 1.5C scenario.",
        "Report embodied carbon intensity (kgCO2e/m2) for newly constructed warehouse facilities.",
        "Provide percentage of critical minerals sourced from conflict-free RMI certified smelters.",
        "Disclose groundwater depletion index in high-water-stress basins using WRI Aqueduct 4.0.",
        "Report annual R&D capital expenditure allocated exclusively to green hydrogen pilots.",
        "Provide number of collective bargaining agreements renegotiated across European subsidiaries.",
        "Disclose nitrogen oxide (NOx) and sulfur oxide (SOx) stack emissions in kilograms.",
        "Report Scope 3 Category 12 end-of-life treatment emissions for retired hardware.",
        "Provide percentage of Tier-1 suppliers with validated SBTi near-term targets.",
        "Disclose hazardous electronic waste exported across Basel Convention borders.",
        "Report average supplier payment terms in days for micro and small enterprises (MSMEs).",
        "Provide biodiversity net-gain acreage restored around mining or manufacturing sites.",
        "Disclose Scope 1 fugitive refrigerant (HFC-134a / R-410A) leakages separately in kg.",
        "Report percentage of fleet vehicles transitioned to zero-emission battery electric drivetrains.",
        "Provide third-party ISO 14064-3 limited assurance fee paid during the fiscal year.",
        "Disclose number of cyber-physical operational technology incidents affecting environmental controls.",
        "Report annual spend on community climate resilience adaptation grants.",
        "Provide lifecycle carbon footprint of flagship product SKU per functional unit.",
        "Disclose proportion of taxonomy-aligned CapEx under EU Taxonomy Article 8.",
        "Report total methane (CH4) flaring volumes across upstream assets.",
        "Provide number of indigenous land consultation hearings held during site expansion.",
        "Disclose percentage of revenue derived from circular product-as-a-service contracts.",
        "Report total hazardous chemical substances of very high concern (SVHC) phased out.",
        "Provide Scope 3 Category 4 upstream freight emissions split by maritime vs air mode.",
        "Disclose board director attendance rate across dedicated ESG committee meetings.",
        "Report number of human rights impact assessments completed in high-risk jurisdictions.",
        "Provide water withdrawal intensity per million USD of operating revenue.",
        "Disclose total verified carbon removal credits retired via direct air capture.",
        "Report employee parental leave retention rate after 12 months.",
        "Provide percentage of cloud workloads running in 24/7 carbon-free energy regions.",
        "Disclose total environmental fines and non-monetary sanctions exceeding $10,000.",
        "Report Scope 3 Category 7 employee commuting mode split survey results.",
        "Provide number of Tier-1 suppliers terminated due to child or forced labor findings.",
        "Disclose annual thermal coal power procurement exposure in MWh.",
        "Report percentage of packaging certified under FSC or PEFC chain-of-custody.",
        "Provide average annual contractor safety training hours per worker.",
        "Disclose net-zero transition plan interim 2030 target baseline year adjustments.",
        "Report percentage of facilities certified under ISO 50001 energy management.",
        "Provide total non-recycled landfill waste disposal cost in reporting currency.",
        "Disclose board cyber and AI governance charter review dates.",
        "Report Scope 3 Category 1 purchased capital goods emissions separately.",
        "Provide number of workplace ergonomics audits conducted across distribution hubs.",
        "Disclose aggregate renewable energy Power Purchase Agreement (PPA) contracted capacity in MW.",
        "Report percentage of total debt linked to sustainability-linked loan KPIs.",
        "Provide ozone-depleting substance (ODS) emissions in CFC-11 equivalents.",
    ]),
]


def build_questionnaires():
    Q_DIR.mkdir(parents=True, exist_ok=True)

    # Build 360-question benchmark with non-standard column headers (tests schema-agnostic detection!)
    # 18 templates x 17 core indicators = 306 answerable/calculable + 54 genuinely missing = 360 questions!
    rows_360 = []
    q_counter = 1
    max_variants = 18
    for v_idx in range(max_variants):
        for ind_id, pillar, fw, unit, prompts in QUESTION_TEMPLATES:
            if v_idx < len(prompts):
                rows_360.append(
                    {
                        "Item_Ref": f"ESG-Q-{q_counter:04d}",
                        "ESG_Domain": pillar,
                        "Standard_Tag": fw,
                        "Disclosure_Prompt": prompts[v_idx],
                        "Target_UOM": unit,
                        "Expected_Indicator_GT": ind_id,
                    }
                )
                q_counter += 1

    # Add remaining missing-disclosure prompts to hit exact 360
    extra_missing = QUESTION_TEMPLATES[-1][4][max_variants:]
    for prompt in extra_missing:
        if len(rows_360) >= 360:
            break
        rows_360.append(
            {
                "Item_Ref": f"ESG-Q-{len(rows_360)+1:04d}",
                "ESG_Domain": "Governance / Value Chain",
                "Standard_Tag": "ESRS / IFRS S2",
                "Disclosure_Prompt": prompt,
                "Target_UOM": "varies",
                "Expected_Indicator_GT": "MISSING-DISCLOSURE",
            }
        )

    # Save CSV + XLSX (drop Expected_Indicator_GT in the uploadable questionnaire, save GT separately!)
    upload_cols = ["Item_Ref", "ESG_Domain", "Standard_Tag", "Disclosure_Prompt", "Target_UOM"]
    csv_360 = Q_DIR / "esg_benchmark_360.csv"
    with open(csv_360, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=upload_cols)
        writer.writeheader()
        for r in rows_360:
            writer.writerow({k: r[k] for k in upload_cols})

    xlsx_360 = Q_DIR / "esg_benchmark_360.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "ESG_Questionnaire"
    ws.append(upload_cols)
    for r in rows_360:
        ws.append([r[k] for k in upload_cols])
    wb.save(xlsx_360)

    gt_360 = Q_DIR / "esg_benchmark_360_ground_truth.json"
    gt_360.write_text(json.dumps(rows_360, indent=2), encoding="utf-8")

    # Build 1,000-question stress-test questionnaire (with different column names!)
    stress_cols = ["QID", "Pillar_Topic", "Framework_Reference", "Metric_Requested", "Unit"]
    csv_1000 = Q_DIR / "esg_stress_test_1000.csv"
    with open(csv_1000, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=stress_cols)
        writer.writeheader()
        for i in range(1000):
            src = rows_360[i % len(rows_360)]
            suffix = "" if i < len(rows_360) else f" [Site/Entity Batch #{(i // len(rows_360)) + 1}]"
            writer.writerow(
                {
                    "QID": f"STRESS-{i+1:04d}",
                    "Pillar_Topic": src["ESG_Domain"],
                    "Framework_Reference": src["Standard_Tag"],
                    "Metric_Requested": src["Disclosure_Prompt"] + suffix,
                    "Unit": src["Target_UOM"],
                }
            )

    print(f"Generated {len(rows_360)} benchmark questions -> {csv_360.name}, {xlsx_360.name}")
    print(f"Generated 1000 stress-test questions -> {csv_1000.name}")


def build_multiformat_fixtures():
    """Create Excel (merged cells, hidden sheets, formulas), Word (.docx), and Scanned Image PDF fixtures."""
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Excel Workbook with Merged Cells, Hidden Sheet, and Formulas
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Emissions_Summary"
    ws1.merge_cells("A1:E1")
    ws1["A1"] = "Company: Horizon CleanTech Ltd | Reporting year: 2025 | Facility: Bengaluru Campus"
    ws1.append(["Metric", "Facility", "Value", "Unit", "Reporting Year"])
    ws1.append(["Electricity consumption", "Bengaluru Campus", 10000, "MWh", "2025"])
    ws1.append(["Renewable energy consumption", "Bengaluru Campus", 4500, "MWh", "2025"])
    ws1.append(["Scope 1 emissions", "Bengaluru Campus", 320, "tonnes CO2e", "2025"])
    ws1.append(["Scope 2 location emissions", "Bengaluru Campus", 4000, "tonnes CO2e", "2025"])
    ws1.append(["Scope 2 market emissions", "Bengaluru Campus", 2200, "tonnes CO2e", "2025"])
    ws1.append(["Scope 3 emissions", "Bengaluru Campus", "=SUM(C6:C7)", "tonnes CO2e", "2025"])  # formula = 6200!
    ws1.append(["Water consumption", "Bengaluru Campus", 9500, "kilolitres", "2025"])
    ws1.append(["Water withdrawal", "Bengaluru Campus", 12000, "kilolitres", "2025"])
    ws1.append(["Waste generated", "Bengaluru Campus", 250, "tonnes", "2025"])
    ws1.append(["Recycled waste", "Bengaluru Campus", 195, "tonnes", "2025"])

    ws_hidden = wb.create_sheet("Hidden_Social_Gov_Audit")
    ws_hidden.sheet_state = "hidden"
    ws_hidden.append(["Indicator", "Value", "Unit", "Year"])
    ws_hidden.append(["Total employees", 2400, "employees", "2025"])
    ws_hidden.append(["Women in workforce", 38.5, "%", "2025"])
    ws_hidden.append(["LTIFR", 0.42, "rate", "2025"])
    ws_hidden.append(["Board independence", 62.5, "%", "2025"])
    ws_hidden.append(["Anti-corruption incidents", 0, "count", "2025"])
    wb.save(FIXTURE_DIR / "horizon_esg_workbook.xlsx")

    # 2. Word (.docx) Supplementary Memo introducing an intentional Scope 1 conflict (Estimated vs Actual / Boundary)
    doc = Document()
    doc.add_heading("Horizon CleanTech Ltd — FY 2025 ESG Audit Supplement", level=1)
    doc.add_paragraph(
        "Company: Horizon CleanTech Ltd. Reporting year: 2025. "
        "This supplementary governance & environmental memo documents additional operational disclosures."
    )
    tbl = doc.add_table(rows=4, cols=4)
    hdr = tbl.rows[0].cells
    hdr[0].text, hdr[1].text, hdr[2].text, hdr[3].text = "Metric", "Value", "Unit", "Notes"
    r1 = tbl.rows[1].cells
    r1[0].text, r1[1].text, r1[2].text, r1[3].text = "Scope 1 emissions", "510", "tonnes CO2e", "Estimated Consolidated Group 2025"
    r2 = tbl.rows[2].cells
    r2[0].text, r2[1].text, r2[2].text, r2[3].text = "Training hours", "42500", "hours", "Actual FY 2025"
    r3 = tbl.rows[3].cells
    r3[0].text, r3[1].text, r3[2].text, r3[3].text = "Water recycled", "3600", "kilolitres", "Bengaluru Campus 2025"
    doc.save(FIXTURE_DIR / "horizon_esg_supplement.docx")

    # 3. Scanned Image PDF (zero text layer — forces OCR path!)
    from PIL import ImageFont

    img = Image.new("RGB", (1500, 520), "white")
    draw = ImageDraw.Draw(img)
    font = None
    for font_candidate in ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(font_candidate).exists():
            font = ImageFont.truetype(font_candidate, 36)
            break
    if font is None:
        try:
            font = ImageFont.load_default(size=32)
        except TypeError:
            font = ImageFont.load_default()
    lines = [
        "SCANNED UTILITY INVOICE - SOLAR ENERGY METER",
        "Company: Horizon CleanTech Ltd   Reporting year: 2025",
        "Renewable energy consumption: 4500 MWh",
        "Water consumption: 9500 kilolitres",
    ]
    y = 45
    for ln in lines:
        draw.text((40, y), ln, fill="black", font=font)
        y += 95
    img_path = FIXTURE_DIR / "scanned_utility_invoice.png"
    img.save(img_path)

    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=1100, height=420)
    page.insert_image(page.rect, filename=str(img_path))
    pdf_doc.save(FIXTURE_DIR / "scanned_utility_invoice.pdf")
    pdf_doc.close()
    print("Generated multi-format Excel, Word, and Scanned PDF fixtures in", FIXTURE_DIR)


if __name__ == "__main__":
    build_questionnaires()
    build_multiformat_fixtures()
