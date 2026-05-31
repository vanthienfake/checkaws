"""
AWS Bedrock 4.x Quota Scanner
====================================
Kiểm tra mô hình 4.x trên AWS Bedrock (search "4."):
- Claude Haiku/Opus/Sonnet 4.x, GLM-4.7, ...
- Hỗ trợ kiểm tra đơn và hàng loạt (TXT / Excel)
"""

import re
import io
import time
import concurrent.futures
from collections import defaultdict

import boto3
import pandas as pd
import streamlit as st
from botocore.config import Config
from botocore.exceptions import ClientError

# ─── Config ───
BOTO_CFG = Config(connect_timeout=8, read_timeout=20, retries={"max_attempts": 2})

BEDROCK_REGIONS = [
    "us-east-1", "us-east-2", "us-west-2",
    "eu-west-1", "eu-west-2", "eu-west-3", "eu-central-1",
    "ap-south-1", "ap-southeast-1", "ap-southeast-2",
    "ap-northeast-1", "ap-northeast-2",
    "sa-east-1", "ca-central-1",
]

# Mapping quốc gia → vùng mặc định AWS gần nhất (tất cả ~195 quốc gia)
COUNTRY_TO_REGION = {
    # ═══ BẮC MỸ ═══
    "US": "us-east-1", "CA": "ca-central-1", "MX": "us-east-1",
    "GT": "us-east-1", "BZ": "us-east-1", "HN": "us-east-1",
    "SV": "us-east-1", "NI": "us-east-1", "CR": "us-east-1",
    "PA": "us-east-1",
    # ═══ CARIBBEAN ═══
    "CU": "us-east-1", "JM": "us-east-1", "HT": "us-east-1",
    "DO": "us-east-1", "PR": "us-east-1", "TT": "us-east-1",
    "BB": "us-east-1", "BS": "us-east-1", "AG": "us-east-1",
    "DM": "us-east-1", "GD": "us-east-1", "KN": "us-east-1",
    "LC": "us-east-1", "VC": "us-east-1", "AW": "us-east-1",
    "CW": "us-east-1", "KY": "us-east-1", "VI": "us-east-1",
    "BM": "us-east-1", "TC": "us-east-1",
    # ═══ NAM MỸ ═══
    "BR": "sa-east-1", "AR": "sa-east-1", "CL": "sa-east-1",
    "CO": "sa-east-1", "PE": "sa-east-1", "VE": "sa-east-1",
    "EC": "sa-east-1", "BO": "sa-east-1", "PY": "sa-east-1",
    "UY": "sa-east-1", "GY": "sa-east-1", "SR": "sa-east-1",
    "GF": "sa-east-1", "FK": "sa-east-1",
    # ═══ TÂY ÂU ═══
    "GB": "eu-west-2", "IE": "eu-west-1", "FR": "eu-west-3",
    "ES": "eu-west-3", "PT": "eu-west-1", "AD": "eu-west-3",
    "MC": "eu-west-3", "GI": "eu-west-1", "MT": "eu-central-1",
    "IS": "eu-west-1", "JE": "eu-west-2", "GG": "eu-west-2",
    "IM": "eu-west-2",
    # ═══ TRUNG ÂU ═══
    "DE": "eu-central-1", "AT": "eu-central-1", "CH": "eu-central-1",
    "NL": "eu-central-1", "BE": "eu-central-1", "LU": "eu-central-1",
    "LI": "eu-central-1",
    # ═══ NAM ÂU ═══
    "IT": "eu-central-1", "GR": "eu-central-1", "HR": "eu-central-1",
    "SI": "eu-central-1", "BA": "eu-central-1", "ME": "eu-central-1",
    "RS": "eu-central-1", "MK": "eu-central-1", "AL": "eu-central-1",
    "XK": "eu-central-1", "CY": "eu-central-1",
    # ═══ BẮC ÂU / SCANDINAVIA ═══
    "SE": "eu-central-1", "NO": "eu-central-1", "FI": "eu-central-1",
    "DK": "eu-central-1", "GL": "eu-west-1", "FO": "eu-west-1",
    # ═══ ĐÔNG ÂU ═══
    "PL": "eu-central-1", "CZ": "eu-central-1", "SK": "eu-central-1",
    "HU": "eu-central-1", "RO": "eu-central-1", "BG": "eu-central-1",
    "UA": "eu-central-1", "MD": "eu-central-1", "BY": "eu-central-1",
    "LT": "eu-central-1", "LV": "eu-central-1", "EE": "eu-central-1",
    # ═══ NGA / TRUNG Á ═══
    "RU": "eu-central-1", "KZ": "ap-south-1", "UZ": "ap-south-1",
    "TM": "ap-south-1", "KG": "ap-south-1", "TJ": "ap-south-1",
    "GE": "eu-central-1", "AM": "eu-central-1", "AZ": "eu-central-1",
    # ═══ TRUNG ĐÔNG ═══
    "AE": "ap-south-1", "SA": "ap-south-1", "QA": "ap-south-1",
    "KW": "ap-south-1", "BH": "ap-south-1", "OM": "ap-south-1",
    "YE": "ap-south-1", "IQ": "ap-south-1", "IR": "ap-south-1",
    "JO": "eu-central-1", "LB": "eu-central-1", "SY": "eu-central-1",
    "IL": "eu-central-1", "PS": "eu-central-1", "TR": "eu-central-1",
    # ═══ NAM Á ═══
    "IN": "ap-south-1", "PK": "ap-south-1", "BD": "ap-south-1",
    "LK": "ap-south-1", "NP": "ap-south-1", "BT": "ap-south-1",
    "MV": "ap-south-1", "AF": "ap-south-1", "MM": "ap-southeast-1",
    # ═══ ĐÔNG NAM Á ═══
    "SG": "ap-southeast-1", "MY": "ap-southeast-1", "TH": "ap-southeast-1",
    "VN": "ap-southeast-1", "PH": "ap-southeast-1", "ID": "ap-southeast-1",
    "KH": "ap-southeast-1", "LA": "ap-southeast-1", "BN": "ap-southeast-1",
    "TL": "ap-southeast-1",
    # ═══ ĐÔNG Á ═══
    "JP": "ap-northeast-1", "KR": "ap-northeast-2", "CN": "ap-northeast-1",
    "HK": "ap-southeast-1", "MO": "ap-southeast-1", "TW": "ap-northeast-1",
    "MN": "ap-northeast-1",
    # ═══ CHÂU ĐẠI DƯƠNG ═══
    "AU": "ap-southeast-2", "NZ": "ap-southeast-2", "FJ": "ap-southeast-2",
    "PG": "ap-southeast-2", "WS": "ap-southeast-2", "TO": "ap-southeast-2",
    "VU": "ap-southeast-2", "SB": "ap-southeast-2", "KI": "ap-southeast-2",
    "MH": "ap-southeast-2", "FM": "ap-southeast-2", "PW": "ap-southeast-2",
    "NR": "ap-southeast-2", "TV": "ap-southeast-2", "CK": "ap-southeast-2",
    "NU": "ap-southeast-2", "NC": "ap-southeast-2", "PF": "ap-southeast-2",
    "GU": "ap-northeast-1",
    # ═══ BẮC PHI ═══
    "EG": "eu-central-1", "LY": "eu-central-1", "TN": "eu-central-1",
    "DZ": "eu-west-3", "MA": "eu-west-3", "MR": "eu-west-1",
    "SD": "eu-central-1", "SS": "eu-central-1",
    # ═══ TÂY PHI ═══
    "NG": "eu-west-1", "GH": "eu-west-1", "CI": "eu-west-1",
    "SN": "eu-west-1", "ML": "eu-west-1", "BF": "eu-west-1",
    "NE": "eu-west-1", "GN": "eu-west-1", "BJ": "eu-west-1",
    "TG": "eu-west-1", "SL": "eu-west-1", "LR": "eu-west-1",
    "GM": "eu-west-1", "GW": "eu-west-1", "CV": "eu-west-1",
    # ═══ ĐÔNG PHI ═══
    "KE": "eu-west-1", "TZ": "eu-west-1", "UG": "eu-west-1",
    "ET": "eu-central-1", "SO": "eu-central-1", "RW": "eu-west-1",
    "BI": "eu-west-1", "ER": "eu-central-1", "DJ": "eu-central-1",
    "MG": "ap-south-1", "MU": "ap-south-1", "SC": "ap-south-1",
    "KM": "ap-south-1",
    # ═══ TRUNG PHI ═══
    "CD": "eu-west-1", "CM": "eu-west-1", "CF": "eu-west-1",
    "CG": "eu-west-1", "GA": "eu-west-1", "GQ": "eu-west-1",
    "TD": "eu-west-1", "AO": "eu-west-1",
    # ═══ NAM PHI ═══
    "ZA": "eu-west-1", "NA": "eu-west-1", "BW": "eu-west-1",
    "ZW": "eu-west-1", "MZ": "eu-west-1", "ZM": "eu-west-1",
    "MW": "eu-west-1", "LS": "eu-west-1", "SZ": "eu-west-1",
}


def get_default_region(country_code):
    """Map mã quốc gia → vùng mặc định AWS gần nhất."""
    if not country_code or country_code == "N/A":
        return "us-east-1"
    return COUNTRY_TO_REGION.get(country_code, "us-east-1")


# ─── Helpers ───

def detect_account(ak, sk):
    """Xác thực tài khoản — STS là global nên chỉ cần 1 call."""
    try:
        sts = boto3.client("sts", aws_access_key_id=ak, aws_secret_access_key=sk,
                           region_name="us-east-1", config=BOTO_CFG)
        info = sts.get_caller_identity()
        return "us-east-1", info.get("Account", "N/A")
    except Exception:
        return None, None


def get_account_country(ak, sk):
    """Lấy quốc gia của tài khoản từ contact information."""
    try:
        account = boto3.client("account", aws_access_key_id=ak,
                               aws_secret_access_key=sk, region_name="us-east-1",
                               config=BOTO_CFG)
        resp = account.get_contact_information()
        contact = resp.get("ContactInformation", {})
        return contact.get("CountryCode", "N/A")
    except Exception:
        return "N/A"


def format_number(val):
    """Chuyển số thành dạng dễ đọc."""
    if val is None or val == 0:
        return "0"
    if val >= 1_000_000:
        v = val / 1_000_000
        return f"{v:,.0f}M" if v == int(v) else f"{v:,.1f}M"
    if val >= 1_000:
        v = val / 1_000
        return f"{v:,.0f}K" if v == int(v) else f"{v:,.1f}K"
    return f"{val:,.0f}"


def is_model_active(tpm, rpm):
    """
    Mô hình hoạt động khi CẢ HAI TPM và RPM đều có giá trị thực (không phải 0 hoặc -).
    Chỉ cần 1 trong 2 là 0 hoặc - → không hoạt động.
    """
    inactive = {"0", "-", ""}
    return tpm not in inactive and rpm not in inactive


def parse_quota_name(name):
    """
    Parse quota name thành (model_name, provider, inference_type, metric).
    Ví dụ:
      "Cross-region model inference tokens per minute for Anthropic Claude Sonnet 4.6"
      -> ("Claude Sonnet 4.6", "Anthropic", "Geo cross-region", "TPM")
      "On-demand InvokeModel requests per minute for Z.ai GLM-4.7"
      -> ("GLM-4.7", "Z.ai", "On-demand", "RPM")
    """
    name_lower = name.lower()

    # Metric
    if "tokens per minute" in name_lower:
        metric = "TPM"
    elif "requests per minute" in name_lower:
        metric = "RPM"
    else:
        metric = "Other"

    # Inference type
    if "global cross-region" in name_lower:
        inf_type = "Global cross-region"
    elif "cross-region" in name_lower:
        inf_type = "Geo cross-region"
    elif "on-demand" in name_lower or "on demand" in name_lower:
        inf_type = "On-demand"
    elif "batch" in name_lower:
        inf_type = "Batch"
    else:
        inf_type = "Other"

    # Trích xuất model name + provider từ "... for <Provider> <Model>"
    model_name = ""
    provider = ""

    match = re.search(r"for\s+(.+)$", name, re.IGNORECASE)
    if match:
        full_model = match.group(1).strip()
        full_model = re.sub(r"\s*model\s*$", "", full_model, flags=re.IGNORECASE).strip()

        known_providers = [
            "Anthropic", "Z.ai", "Meta", "Amazon", "Mistral AI",
            "Cohere", "AI21 Labs", "Stability AI", "Stability",
        ]
        provider_found = False
        for p in known_providers:
            if full_model.lower().startswith(p.lower()):
                provider = p
                model_name = full_model[len(p):].strip()
                provider_found = True
                break

        if not provider_found:
            parts = full_model.split(None, 1)
            if len(parts) == 2:
                provider = parts[0]
                model_name = parts[1]
            else:
                model_name = full_model

    return model_name, provider, inf_type, metric


# ─── Danh sách 17 mô hình 4.x cần kiểm tra ───
# Mapping: (Model name, Provider, Inference type) → model_id để test
MODELS_4X = [
    # Claude Haiku 4.5
    {"name": "Claude Haiku 4.5",     "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-haiku-4-5-20251001-v1:0"},
    {"name": "Claude Haiku 4.5",     "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-haiku-4-5-20251001-v1:0"},
    # Claude Opus 4.1
    {"name": "Claude Opus 4.1",      "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-opus-4-1"},
    # Claude Opus 4.5
    {"name": "Claude Opus 4.5",      "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-opus-4-5"},
    {"name": "Claude Opus 4.5",      "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-opus-4-5"},
    # Claude Opus 4.6 V1
    {"name": "Claude Opus 4.6 V1",   "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-opus-4-6-v1"},
    {"name": "Claude Opus 4.6 V1",   "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-opus-4-6-v1"},
    # Claude Opus 4.7
    {"name": "Claude Opus 4.7",      "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-opus-4-7"},
    {"name": "Claude Opus 4.7",      "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-opus-4-7"},
    # Claude Sonnet 4.5 V1
    {"name": "Claude Sonnet 4.5 V1", "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-sonnet-4-5-v1"},
    {"name": "Claude Sonnet 4.5 V1", "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-sonnet-4-5-v1"},
    # Claude Sonnet 4.5 V1 1M
    {"name": "Claude Sonnet 4.5 V1 1M Context Length", "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-sonnet-4-5-v1-1m"},
    {"name": "Claude Sonnet 4.5 V1 1M Context Length", "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-sonnet-4-5-v1-1m"},
    # Claude Sonnet 4.6
    {"name": "Claude Sonnet 4.6",    "provider": "Anthropic", "inf_type": "Global cross-region", "model_id": "anthropic.claude-sonnet-4-6"},
    {"name": "Claude Sonnet 4.6",    "provider": "Anthropic", "inf_type": "Geo cross-region",    "model_id": "us.anthropic.claude-sonnet-4-6"},
    # GLM-4.7
    {"name": "GLM-4.7",             "provider": "Z.ai",      "inf_type": "On-demand",           "model_id": "zai.glm-4-7"},
    {"name": "GLM-4.7 Flash",       "provider": "Z.ai",      "inf_type": "On-demand",           "model_id": "zai.glm-4-7-flash"},
]


def _get_quota_map(ak, sk, region, max_retries=2):
    """
    Lấy quota values từ Service Quotas — CÙNG NGUỒN DỮ LIỆU với trang Bedrock Model Quotas console.
    Trả về dict {(model_name, inf_type): {TPM, RPM}}.
    """
    for attempt in range(max_retries):
        quota_map = {}
        try:
            sq = boto3.client("service-quotas", aws_access_key_id=ak,
                              aws_secret_access_key=sk, region_name=region, config=BOTO_CFG)
            paginator = sq.get_paginator("list_service_quotas")
            for page in paginator.paginate(ServiceCode="bedrock"):
                for q in page.get("Quotas", []):
                    qname = q.get("QuotaName", "")
                    if "per minute" not in qname.lower() or "4." not in qname:
                        continue
                    model_name, provider, inf_type, metric = parse_quota_name(qname)
                    if not model_name or metric not in ("TPM", "RPM"):
                        continue
                    key = (model_name, inf_type)
                    if key not in quota_map:
                        quota_map[key] = {"TPM": "-", "RPM": "-"}

                    value = q.get("Value", 0)
                    quota_map[key][metric] = format_number(value)

            return quota_map
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("AccessDeniedException", "UnauthorizedAccess"):
                return {}
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
    return {}


def check_models_in_region(ak, sk, region):
    """
    Kiểm tra mô hình 4.x trong 1 vùng.
    Dùng Service Quotas — CÙNG dữ liệu với trang Bedrock console Model Quotas.
    Hiện đúng giá trị: "-" nếu không có, "0" nếu bằng 0, số thực nếu có.
    """
    try:
        quota_map = _get_quota_map(ak, sk, region)

        rows = []
        for m in MODELS_4X:
            key = (m["name"], m["inf_type"])
            qdata = quota_map.get(key, {})

            rows.append({
                "Model name": m["name"],
                "Provider": m["provider"],
                "Inference type": m["inf_type"],
                "TPM": qdata.get("TPM", "-"),
                "RPM": qdata.get("RPM", "-"),
            })

        return rows, None

    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "AccessDeniedException":
            return None, "Không có quyền"
        return None, str(e)
    except Exception as e:
        return None, str(e)


def get_ec2_ondemand_quota(ak, sk, region):
    """Lấy giới hạn Running On-Demand Standard instances."""
    try:
        sq = boto3.client("service-quotas", aws_access_key_id=ak,
                          aws_secret_access_key=sk, region_name=region, config=BOTO_CFG)
        try:
            resp = sq.get_service_quota(ServiceCode="ec2", QuotaCode="L-1216C47A")
        except ClientError:
            resp = sq.get_aws_default_service_quota(ServiceCode="ec2", QuotaCode="L-1216C47A")

        q = resp.get("Quota", {})
        val = q.get("Value", 0)
        is_default = q.get("Value") == q.get("DefaultValue")
        return f"{val:,.0f}", "Mặc định" if is_default else "Tùy chỉnh"
    except Exception:
        return "Lỗi", "—"


# ─── Core check ───

def check_account(ak, sk, progress_callback=None):
    """Kiểm tra đầy đủ 1 tài khoản — giới hạn 3 vùng đồng thời để tránh throttle."""
    # 1. Xác thực
    _, account_id = detect_account(ak, sk)
    if account_id is None:
        return {
            "status": "error",
            "error": "Không thể xác thực — kiểm tra lại AK/SK.",
            "account_id": None,
        }

    # 2. Lấy quốc gia → xác định vùng mặc định
    country = get_account_country(ak, sk)
    default_region = get_default_region(country)

    # 3. EC2 quota (1 call riêng)
    ec2_val, ec2_type = get_ec2_ondemand_quota(ak, sk, default_region)

    # 4. Quét Bedrock — 7 vùng đồng thời (Service Quotas API nhẹ, không bị throttle)
    all_regions_data = {}
    total = len(BEDROCK_REGIONS)
    done = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        futures = {}
        for r in BEDROCK_REGIONS:
            f = pool.submit(check_models_in_region, ak, sk, r)
            futures[f] = r

        try:
            for f in concurrent.futures.as_completed(futures, timeout=120):
                region = futures[f]
                try:
                    rows, error = f.result(timeout=60)
                    all_regions_data[region] = {"quotas": rows, "error": error}
                except Exception as e:
                    all_regions_data[region] = {"quotas": None, "error": str(e)}
                done += 1
                if progress_callback:
                    progress_callback(done, total, region)
        except concurrent.futures.TimeoutError:
            pass

    # 3. Xác định mô hình hoạt động theo vùng
    active_regions = {}
    for region in BEDROCK_REGIONS:
        data = all_regions_data.get(region, {})
        rows = data.get("quotas")
        if rows:
            active_models = [r for r in rows if is_model_active(r["TPM"], r["RPM"])]
            if active_models:
                active_regions[region] = active_models

    return {
        "status": "ok",
        "account_id": account_id,
        "default_region": default_region,
        "country": country,
        "ec2_val": ec2_val,
        "ec2_type": ec2_type,
        "active_regions": active_regions,
        "all_regions_data": all_regions_data,
    }


# ─── Display ───

def display_result(result, key_prefix=""):
    """Hiển thị kết quả cho 1 tài khoản."""
    if result["status"] == "error":
        st.error(f"❌ {result['error']}")
        return

    default_region = result["default_region"]
    active_regions = result["active_regions"]
    all_regions_data = result["all_regions_data"]

    # Quốc gia + EC2
    st.markdown("#### 📦 Thông tin tài khoản")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🌍 Quốc gia", result.get("country", "N/A"))
    c2.metric("Instance Family", "A, C, D, H, I, M, R, T, Z")
    c3.metric("EC2 vCPUs", result["ec2_val"])
    c4.metric("Loại", result["ec2_type"])

    st.divider()

    # Bedrock 4.x
    if not active_regions:
        st.error("❌ **Không hoạt động** — Không có mô hình 4.x nào truy cập được trên tất cả các vùng.")
    else:
        total_active = sum(len(models) for models in active_regions.values())
        st.success(
            f"✅ **{total_active} mô hình hoạt động** trên **{len(active_regions)} vùng**"
        )

        for region in BEDROCK_REGIONS:
            if region not in active_regions:
                continue
            active_models = active_regions[region]
            is_default = " ⭐" if region == default_region else ""
            st.markdown(f"**🟢 {region}{is_default} — {len(active_models)} mô hình hoạt động**")
            df = pd.DataFrame(active_models)
            st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Nút xem thêm: hiển thị tất cả vùng ──
    with st.expander(f"📋 Hiển thị thêm — Tất cả {len(BEDROCK_REGIONS)} vùng", expanded=False):
        for region in BEDROCK_REGIONS:
            data = all_regions_data.get(region, {})
            rows = data.get("quotas")
            error = data.get("error")

            is_default = " ⭐" if region == default_region else ""
            row_count = len(rows) if rows else 0

            if error:
                st.markdown(f"**🌐 {region}{is_default}** — ⚠️ {error}")
            elif row_count > 0:
                active_count = sum(1 for r in rows if is_model_active(r["TPM"], r["RPM"]))
                st.markdown(
                    f"**🌐 {region}{is_default}** — "
                    f"17 mô hình ({active_count} hoạt động)"
                )
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.markdown(f"**🌐 {region}{is_default}** — ⚪ Không có dữ liệu")


# ─── File parsing ───

def parse_accounts_txt(content):
    """Parse TXT: mỗi dòng AK|SK."""
    accounts = []
    for line in content.strip().split("\n"):
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = line.split("|", 1)
        ak, sk = parts[0].strip(), parts[1].strip()
        if ak and sk:
            accounts.append((ak, sk))
    return accounts


def parse_accounts_paste(content):
    """Parse text dán trực tiếp: hỗ trợ tab, pipe, hoặc space-separated."""
    accounts = []
    for line in content.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Ưu tiên: tab → pipe → khoảng trắng (2+ spaces hoặc split thành đúng 2 phần)
        if "\t" in line:
            parts = line.split("\t", 1)
        elif "|" in line:
            parts = line.split("|", 1)
        else:
            # Tách bằng khoảng trắng (hỗ trợ copy từ terminal, text có nhiều spaces)
            parts = line.split()
            if len(parts) != 2:
                continue
        ak, sk = parts[0].strip(), parts[1].strip()
        if ak and sk:
            accounts.append((ak, sk))
    return accounts


def parse_accounts_excel(file_bytes, filename):
    """Parse Excel: cột A = AK, cột B = SK."""
    try:
        engine = "openpyxl" if filename.endswith(".xlsx") else "xlrd"
        df = pd.read_excel(io.BytesIO(file_bytes), header=None, engine=engine)
        accounts = []
        for _, row in df.iterrows():
            if len(row) < 2:
                continue
            ak = str(row.iloc[0]).strip() if pd.notna(row.iloc[0]) else ""
            sk = str(row.iloc[1]).strip() if pd.notna(row.iloc[1]) else ""
            if ak and sk and ak != "nan" and sk != "nan":
                accounts.append((ak, sk))
        return accounts
    except Exception as e:
        st.error(f"❌ Lỗi đọc file Excel: {e}")
        return []


# ─── UI ───

def main():
    st.set_page_config(page_title="AWS Bedrock 4.x Scanner", page_icon="🔍", layout="wide")

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif !important; }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🔍 AWS Bedrock 4.x — Quota Scanner")
    st.caption("Kiểm tra mô hình 4.x (Claude, GLM, ...) — Hoạt động = cả TPM và RPM đều có giá trị")

    tab1, tab2 = st.tabs(["🔑 Kiểm tra đơn", "📁 Kiểm tra hàng loạt"])

    # ═══════════════════════════════════════════
    # Tab 1: Kiểm tra đơn
    # ═══════════════════════════════════════════
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            ak = st.text_input("🔑 Access Key ID", placeholder="AKIA…", key="s_ak")
        with col2:
            sk = st.text_input("🔒 Secret Access Key", type="password", placeholder="wJalrXUtnFE…", key="s_sk")

        if st.button("🚀 Bắt đầu kiểm tra", type="primary", use_container_width=True, key="s_btn"):
            if not ak or not sk:
                st.error("Vui lòng nhập đầy đủ Access Key và Secret Key.")
                return

            progress = st.progress(0, text="🔄 Đang xác thực…")

            def on_progress(done, total, region):
                progress.progress(done / total, text=f"Đang quét {region}… ({done}/{total})")

            result = check_account(ak.strip(), sk.strip(), on_progress)
            progress.progress(1.0, text="✅ Hoàn tất!")

            if result["status"] == "ok":
                st.success(
                    f"✅ Tài khoản: **{result['account_id']}** — "
                    f"Quốc gia: **{result.get('country', 'N/A')}** — "
                    f"Vùng mặc định: **{result['default_region']}**"
                )
            st.divider()
            display_result(result)

    # ═══════════════════════════════════════════
    # Tab 2: Kiểm tra hàng loạt
    # ═══════════════════════════════════════════
    with tab2:
        st.markdown("""
        **📋 Hỗ trợ 2 cách nhập:**
        1. **Dán trực tiếp** — Copy từ Google Sheets hoặc nhập tay (mỗi dòng: `AccessKey  SecretKey` phân tách bằng Tab hoặc `|`)
        2. **Tải file** — TXT (`AK|SK` mỗi dòng) hoặc Excel (cột A = AK, cột B = SK)
        """)

        paste_input = st.text_area(
            "📋 Dán danh sách tài khoản (copy từ Google Sheets hoặc nhập tay)",
            placeholder="AKIA…\t secret_key_1\nAKIA…\t secret_key_2",
            height=150,
            key="b_paste",
        )

        uploaded = st.file_uploader(
            "📂 Hoặc tải file danh sách tài khoản",
            type=["txt", "xlsx", "xls"],
            key="b_file",
        )

        if st.button(
            "🚀 Kiểm tra tất cả", type="primary", use_container_width=True, key="b_btn"
        ):
            accounts = []

            # 1. Parse từ ô dán trực tiếp
            if paste_input and paste_input.strip():
                accounts.extend(parse_accounts_paste(paste_input))

            # 2. Parse từ file upload
            if uploaded:
                filename = uploaded.name.lower()
                file_bytes = uploaded.read()
                if filename.endswith(".txt"):
                    content = file_bytes.decode("utf-8", errors="ignore")
                    accounts.extend(parse_accounts_txt(content))
                elif filename.endswith((".xlsx", ".xls")):
                    accounts.extend(parse_accounts_excel(file_bytes, filename))

            if not accounts:
                st.error("❌ Không tìm thấy tài khoản hợp lệ trong file.")
            else:
                st.info(f"📋 Tìm thấy **{len(accounts)} tài khoản** trong file.")
                st.divider()

                # Xử lý hàng loạt — batch 5 tài khoản song song (tránh quá tải thread)
                BATCH_SIZE = 5
                all_results = [None] * len(accounts)
                progress = st.progress(0, text="Bắt đầu…")
                done_count = 0
                total_accounts = len(accounts)

                for batch_start in range(0, total_accounts, BATCH_SIZE):
                    batch_end = min(batch_start + BATCH_SIZE, total_accounts)
                    batch = accounts[batch_start:batch_end]
                    batch_label = f"Batch {batch_start // BATCH_SIZE + 1}"

                    progress.progress(
                        batch_start / total_accounts,
                        text=f"🔄 {batch_label}: kiểm tra TK {batch_start + 1}–{batch_end}/{total_accounts}…"
                    )

                    def _check(item):
                        idx, (a, s) = item
                        try:
                            return idx, check_account(a, s)
                        except Exception as e:
                            return idx, {"status": "error", "error": str(e), "account_id": None}

                    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as pool:
                        futures = [
                            pool.submit(_check, (batch_start + i, cred))
                            for i, cred in enumerate(batch)
                        ]
                        try:
                            for f in concurrent.futures.as_completed(futures, timeout=180):
                                try:
                                    idx, result = f.result(timeout=60)
                                except Exception:
                                    done_count += 1
                                    progress.progress(
                                        done_count / total_accounts,
                                        text=f"🔄 Hoàn thành {done_count}/{total_accounts} tài khoản…"
                                    )
                                    continue
                                all_results[idx] = result
                                done_count += 1
                                progress.progress(
                                    done_count / total_accounts,
                                    text=f"🔄 Hoàn thành {done_count}/{total_accounts} tài khoản…"
                                )
                        except concurrent.futures.TimeoutError:
                            # Đếm các TK chưa xong trong batch này
                            remaining = batch_end - batch_start - (done_count - (total_accounts - len(accounts) + batch_start))
                            done_count = batch_end  # Đánh dấu cả batch đã xong
                            progress.progress(
                                done_count / total_accounts,
                                text=f"⚠️ {batch_label} timeout — bỏ qua TK chưa xong…"
                            )

                progress.progress(1.0, text="✅ Hoàn tất tất cả!")

                # Xử lý kết quả timeout (None → error)
                all_results = [
                    r if r is not None
                    else {"status": "error", "error": "Timeout — quá thời gian chờ", "account_id": None}
                    for r in all_results
                ]

                # ── Bảng tổng kết ──
                st.subheader("📊 Tổng kết")
                summary_rows = []
                for idx, r in enumerate(all_results):
                    if r["status"] == "error":
                        summary_rows.append({
                            "#": idx + 1,
                            "Account ID": "Lỗi xác thực",
                            "Quốc gia": "-",
                            "EC2 vCPUs": "-",
                            "Trạng thái": "❌ Lỗi",
                            "Vùng hoạt động": 0,
                            "Mô hình hoạt động": 0,
                        })
                    else:
                        active = r["active_regions"]
                        total_active = sum(len(m) for m in active.values())
                        summary_rows.append({
                            "#": idx + 1,
                            "Account ID": r["account_id"],
                            "Quốc gia": r.get("country", "N/A"),
                            "EC2 vCPUs": r["ec2_val"],
                            "Trạng thái": "✅ Hoạt động" if total_active > 0 else "❌ Không hoạt động",
                            "Vùng hoạt động": len(active),
                            "Mô hình hoạt động": total_active,
                        })

                df_summary = pd.DataFrame(summary_rows)
                st.dataframe(df_summary, use_container_width=True, hide_index=True)

                # Đếm thống kê
                ok_count = sum(1 for r in all_results if r["status"] == "ok")
                active_count = sum(
                    1 for r in all_results
                    if r["status"] == "ok" and r["active_regions"]
                )
                err_count = sum(1 for r in all_results if r["status"] == "error")

                c1, c2, c3 = st.columns(3)
                c1.metric("Tổng tài khoản", len(all_results))
                c2.metric("✅ Có hoạt động", active_count)
                c3.metric("❌ Không hoạt động / Lỗi", ok_count - active_count + err_count)

                # ── Chi tiết từng tài khoản ──
                st.divider()
                st.subheader("📝 Chi tiết từng tài khoản")

                for idx, r in enumerate(all_results):
                    acct = r.get("account_id", f"#{idx + 1}")
                    if r["status"] == "error":
                        with st.expander(f"❌ TK {idx + 1}: Lỗi xác thực", expanded=False):
                            st.error(r["error"])
                        continue

                    total_active = sum(len(m) for m in r["active_regions"].values())
                    if total_active > 0:
                        label = f"✅ TK {idx + 1}: {acct} — {total_active} mô hình hoạt động"
                    else:
                        label = f"❌ TK {idx + 1}: {acct} — Không hoạt động"

                    with st.expander(label, expanded=(total_active > 0)):
                        display_result(r, key_prefix=f"b{idx}_")


if __name__ == "__main__":
    main()
