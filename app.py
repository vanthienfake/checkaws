"""
AWS Bedrock Claude 4 Quota Scanner
====================================
Kiểm tra giới hạn (Service Quotas) mô hình Claude 4 trên AWS Bedrock.
"""

import re
import concurrent.futures
from collections import defaultdict

import boto3
import streamlit as st
from botocore.config import Config
from botocore.exceptions import ClientError

# ─── Config ───
BOTO_CFG = Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 2})

BEDROCK_REGIONS = [
    "us-east-1", "us-east-2", "us-west-2",
    "eu-west-1", "eu-west-2", "eu-west-3", "eu-central-1",
    "ap-south-1", "ap-southeast-1", "ap-southeast-2",
    "ap-northeast-1", "ap-northeast-2",
    "sa-east-1", "ca-central-1",
]


# ─── Helpers ───

def detect_account(ak, sk):
    """Xác thực và lấy thông tin tài khoản."""
    for region in ["us-east-1", "us-west-2", "eu-central-1"]:
        try:
            sts = boto3.client("sts", aws_access_key_id=ak, aws_secret_access_key=sk,
                               region_name=region, config=BOTO_CFG)
            info = sts.get_caller_identity()
            return region, info.get("Account", "N/A")
        except Exception:
            continue
    return "us-east-1", "N/A"


def format_number(val):
    """Chuyển số thành dạng dễ đọc: 1000 -> 1K, 1000000 -> 1M."""
    if val is None or val == 0:
        return "0"
    if val >= 1_000_000:
        v = val / 1_000_000
        return f"{v:,.0f}M" if v == int(v) else f"{v:,.1f}M"
    if val >= 1_000:
        v = val / 1_000
        return f"{v:,.0f}K" if v == int(v) else f"{v:,.1f}K"
    return f"{val:,.0f}"


def parse_quota_name(name):
    """
    Parse quota name thành (model_name, inference_type, metric).
    Ví dụ:
      "Cross-region model inference tokens per minute for Anthropic Claude Sonnet 4 V1"
      -> ("Claude Sonnet 4 V1", "Geo cross-region", "TPM")
    """
    name_lower = name.lower()

    # Xác định metric: TPM hay RPM
    if "tokens per minute" in name_lower or "token" in name_lower:
        metric = "TPM"
    elif "requests per minute" in name_lower or "request" in name_lower:
        metric = "RPM"
    elif "tokens per day" in name_lower:
        metric = "TPD"
    else:
        metric = "Other"

    # Xác định inference type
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

    # Trích xuất tên model: lấy phần sau "Anthropic" hoặc "for Anthropic"
    model_name = ""
    match = re.search(r"(?:for\s+)?Anthropic\s+(.+)", name, re.IGNORECASE)
    if match:
        model_name = match.group(1).strip()
        # Xóa các đuôi thừa
        model_name = re.sub(r"\s*model\s*$", "", model_name, flags=re.IGNORECASE).strip()

    return model_name, inf_type, metric


def get_bedrock_claude4_quotas(ak, sk, region):
    """
    Lấy tất cả quota Bedrock cho Claude 4.x từ Anthropic.
    Trả về list dạng: [{"Model name", "Provider", "Inference type", "TPM", "RPM"}, ...]
    """
    raw_quotas = []

    try:
        sq = boto3.client("service-quotas", aws_access_key_id=ak,
                          aws_secret_access_key=sk, region_name=region, config=BOTO_CFG)

        # Thử applied quotas trước
        sources = [
            ("list_service_quotas", False),
            ("list_aws_default_service_quotas", True),
        ]

        for method_name, is_default_source in sources:
            try:
                paginator = sq.get_paginator(method_name)
                for page in paginator.paginate(ServiceCode="bedrock"):
                    for q in page.get("Quotas", []):
                        qname = q.get("QuotaName", "")
                        qname_lower = qname.lower()

                        # Chỉ lấy Anthropic + Claude
                        if "anthropic" not in qname_lower or "claude" not in qname_lower:
                            continue

                        # Chỉ lấy Claude 4.x (Claude 4, Claude Sonnet 4, Claude Opus 4, ...)
                        # Loại bỏ Claude 3.x
                        if not re.search(r"claude\s+(?:sonnet|opus|haiku)?\s*4", qname_lower):
                            continue

                        val = q.get("Value", 0)
                        is_default = is_default_source or (q.get("Value") == q.get("DefaultValue"))

                        raw_quotas.append({
                            "name": qname,
                            "value": val,
                            "is_default": is_default,
                        })
            except ClientError:
                continue

    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "AccessDeniedException":
            return None, "Không có quyền truy vấn Service Quotas"
        return None, str(e)
    except Exception as e:
        return None, str(e)

    if not raw_quotas:
        return [], None

    # Gom theo model + inference type -> {TPM, RPM}
    grouped = defaultdict(lambda: {"TPM": "-", "RPM": "-", "TPD": "-"})

    for rq in raw_quotas:
        model_name, inf_type, metric = parse_quota_name(rq["name"])
        if not model_name:
            continue
        key = (model_name, inf_type)
        if metric in ("TPM", "RPM", "TPD"):
            grouped[key][metric] = format_number(rq["value"])

    # Chuyển thành list rows
    rows = []
    for (model_name, inf_type), metrics in sorted(grouped.items()):
        row = {
            "Model name": model_name,
            "Provider": "Anthropic",
            "Inference type": inf_type,
            "TPM": metrics["TPM"],
            "RPM": metrics["RPM"],
        }
        rows.append(row)

    return rows, None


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
    except Exception as e:
        return f"Lỗi", "—"


def scan_region_quotas(ak, sk, region):
    """Quét quota Bedrock Claude 4 cho 1 region."""
    rows, error = get_bedrock_claude4_quotas(ak, sk, region)
    return region, rows, error


# ─── UI ───

def main():
    st.set_page_config(page_title="AWS Bedrock Scanner", page_icon="🔍", layout="wide")

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif !important; }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """, unsafe_allow_html=True)

    st.title("🔍 AWS Bedrock Claude 4 — Quota Scanner")
    st.caption("Kiểm tra giới hạn TPM / RPM của các mô hình Claude 4 (Anthropic) trên từng vùng AWS")

    # ── Input ──
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        ak = st.text_input("🔑 Access Key ID", placeholder="AKIA…")
    with col2:
        sk = st.text_input("🔒 Secret Access Key", type="password", placeholder="wJalrXUtnFE…")

    if st.button("🚀 Bắt đầu kiểm tra", type="primary", use_container_width=True):
        if not ak or not sk:
            st.error("Vui lòng nhập đầy đủ Access Key và Secret Key.")
            return

        # ── Xác thực ──
        with st.spinner("🔄 Đang xác thực…"):
            default_region, account_id = detect_account(ak, sk)

        st.success(f"✅ Tài khoản: **{account_id}** — Vùng mặc định: **{default_region}**")

        # ── EC2 On-Demand ──
        st.divider()
        st.subheader("📦 EC2 On-Demand Standard Instances")
        with st.spinner("Đang lấy EC2 quota…"):
            ec2_val, ec2_type = get_ec2_ondemand_quota(ak, sk, default_region)

        c1, c2, c3 = st.columns(3)
        c1.metric("Instance Family", "A, C, D, H, I, M, R, T, Z")
        c2.metric("Giới hạn (vCPUs)", ec2_val)
        c3.metric("Loại", ec2_type)

        # ── Bedrock Claude 4 Quotas — quét tất cả vùng ──
        st.divider()
        st.subheader("📊 Bedrock Claude 4 — Quotas theo vùng")

        progress = st.progress(0, text="Bắt đầu quét…")
        all_results = {}
        total = len(BEDROCK_REGIONS)
        done = 0

        def _scan(r):
            return scan_region_quotas(ak, sk, r)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(_scan, r): r for r in BEDROCK_REGIONS}
            for f in concurrent.futures.as_completed(futures):
                done += 1
                region, rows, error = f.result()
                all_results[region] = (rows, error)
                progress.progress(done / total, text=f"Đang quét {region}… ({done}/{total})")

        progress.progress(1.0, text="✅ Hoàn tất!")

        # Sắp xếp: vùng mặc định trước, rồi vùng có data, rồi vùng trống
        def sort_key(r):
            rows, err = all_results[r]
            has_data = rows is not None and len(rows) > 0
            return (r != default_region, not has_data, r)

        sorted_regions = sorted(all_results.keys(), key=sort_key)

        for region in sorted_regions:
            rows, error = all_results[region]

            is_default = " ⭐" if region == default_region else ""
            count = len(rows) if rows else 0

            if error:
                label = f"🌐 **{region}**{is_default} — ⚠️ {error}"
            elif count > 0:
                label = f"🌐 **{region}**{is_default} — 🟢 {count} quotas"
            else:
                label = f"🌐 **{region}**{is_default} — ⚪ Không có quota Claude 4"

            with st.expander(label, expanded=(region == default_region)):
                if error:
                    st.warning(error)
                elif rows and len(rows) > 0:
                    import pandas as pd
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("Không tìm thấy quota Claude 4 cho vùng này.")

        # ── Tổng kết ──
        st.divider()
        active = [r for r in sorted_regions if all_results[r][0] and len(all_results[r][0]) > 0]
        if active:
            st.success(
                f"💡 **{len(active)} vùng** có quota Claude 4: `{'`, `'.join(active)}`. "
                "Phân bổ request giữa các vùng để giảm lỗi 429."
            )
        else:
            st.warning("⚠️ Không tìm thấy quota Claude 4 ở bất kỳ vùng nào.")


if __name__ == "__main__":
    main()
