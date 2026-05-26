"""
AWS Bedrock 4.x Quota Scanner
====================================
Kiểm tra mô hình 4.x trên AWS Bedrock (search "4."):
- Claude Haiku/Opus/Sonnet 4.x, GLM-4.7, ...
- Hỗ trợ kiểm tra đơn và hàng loạt (TXT / Excel)
"""

import re
import io
import concurrent.futures
from collections import defaultdict

import boto3
import pandas as pd
import streamlit as st
from botocore.config import Config
from botocore.exceptions import ClientError

# ─── Config ───
BOTO_CFG = Config(connect_timeout=5, read_timeout=15, retries={"max_attempts": 1})

BEDROCK_REGIONS = [
    "us-east-1", "us-east-2", "us-west-2",
    "eu-west-1", "eu-west-2", "eu-west-3", "eu-central-1",
    "ap-south-1", "ap-southeast-1", "ap-southeast-2",
    "ap-northeast-1", "ap-northeast-2",
    "sa-east-1", "ca-central-1",
]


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


def get_bedrock_quotas_4x(ak, sk, region):
    """
    Lấy quota Bedrock chứa "4." — CHỈ 1 LẦN paginate cho nhanh.
    Thử applied trước, nếu không có thì dùng default.
    """
    raw_quotas = []

    try:
        sq = boto3.client("service-quotas", aws_access_key_id=ak,
                          aws_secret_access_key=sk, region_name=region, config=BOTO_CFG)

        def _collect_quotas(method_name):
            """Duyệt 1 lần paginator, trả về list quotas match."""
            found = []
            paginator = sq.get_paginator(method_name)
            for page in paginator.paginate(ServiceCode="bedrock"):
                for q in page.get("Quotas", []):
                    qname = q.get("QuotaName", "")
                    if "per minute" not in qname.lower():
                        continue
                    if "4." not in qname:
                        continue
                    found.append({
                        "name": qname,
                        "value": q.get("Value", 0),
                        "quota_code": q.get("QuotaCode", ""),
                    })
            return found

        # Thử applied quotas trước (giá trị thực)
        try:
            raw_quotas = _collect_quotas("list_service_quotas")
        except ClientError:
            pass

        # Nếu applied trống → dùng default quotas
        if not raw_quotas:
            try:
                raw_quotas = _collect_quotas("list_aws_default_service_quotas")
            except ClientError:
                pass

    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code == "AccessDeniedException":
            return None, "Không có quyền"
        return None, str(e)
    except Exception as e:
        return None, str(e)

    if not raw_quotas:
        return [], None

    # Gom theo model + provider + inference type → {TPM, RPM}
    grouped = defaultdict(lambda: {"TPM": "-", "RPM": "-"})

    for rq in raw_quotas:
        model_name, provider, inf_type, metric = parse_quota_name(rq["name"])
        if not model_name:
            continue
        key = (model_name, provider, inf_type)
        if metric in ("TPM", "RPM"):
            grouped[key][metric] = format_number(rq["value"])

    # Chuyển thành list, sắp xếp theo Model name
    rows = []
    for (model_name, provider, inf_type), metrics in sorted(grouped.items()):
        rows.append({
            "Model name": model_name,
            "Provider": provider,
            "Inference type": inf_type,
            "TPM": metrics["TPM"],
            "RPM": metrics["RPM"],
        })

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
    except Exception:
        return "Lỗi", "—"


# ─── Core check ───

def check_account(ak, sk, progress_callback=None):
    """Kiểm tra đầy đủ 1 tài khoản — TẤT CẢ chạy song song."""
    # 1. Xác thực (3 region song song)
    default_region, account_id = detect_account(ak, sk)
    if account_id is None:
        return {
            "status": "error",
            "error": "Không thể xác thực — kiểm tra lại AK/SK.",
            "account_id": None,
        }

    # 2. EC2 + 14 vùng Bedrock — TẤT CẢ chạy ĐỒNG THỜI (15 luồng)
    all_regions_data = {}
    ec2_val, ec2_type = "Lỗi", "—"
    total = len(BEDROCK_REGIONS)
    done = 0

    def _scan_region(r):
        quotas, error = get_bedrock_quotas_4x(ak, sk, r)
        return ("region", r, quotas, error)

    def _scan_ec2():
        val, typ = get_ec2_ondemand_quota(ak, sk, default_region)
        return ("ec2", val, typ)

    with concurrent.futures.ThreadPoolExecutor(max_workers=15) as pool:
        # Submit tất cả 15 tasks cùng lúc
        futures = []
        futures.append(pool.submit(_scan_ec2))
        for r in BEDROCK_REGIONS:
            futures.append(pool.submit(_scan_region, r))

        for f in concurrent.futures.as_completed(futures):
            result = f.result()
            if result[0] == "ec2":
                ec2_val, ec2_type = result[1], result[2]
            else:
                _, region, quotas, error = result
                all_regions_data[region] = {"quotas": quotas, "error": error}
                done += 1
                if progress_callback:
                    progress_callback(done, total, region)

    # 3. Xác định mô hình hoạt động theo vùng
    active_regions = {}
    for region in BEDROCK_REGIONS:
        data = all_regions_data.get(region, {})
        quotas = data.get("quotas")
        if quotas:
            active_models = [q for q in quotas if is_model_active(q["TPM"], q["RPM"])]
            if active_models:
                active_regions[region] = active_models

    return {
        "status": "ok",
        "account_id": account_id,
        "default_region": default_region,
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

    # EC2
    st.markdown("#### 📦 EC2 On-Demand Standard Instances")
    c1, c2, c3 = st.columns(3)
    c1.metric("Instance Family", "A, C, D, H, I, M, R, T, Z")
    c2.metric("Giới hạn (vCPUs)", result["ec2_val"])
    c3.metric("Loại", result["ec2_type"])

    st.divider()

    # Bedrock 4.x
    if not active_regions:
        # ── Không có mô hình nào hoạt động ──
        st.error("❌ **Không hoạt động** — Không có mô hình 4.x nào có cả TPM và RPM trên tất cả các vùng.")
    else:
        # ── Có mô hình hoạt động → chỉ hiển thị vùng + mô hình hoạt động ──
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
            quotas = data.get("quotas")
            error = data.get("error")

            is_default = " ⭐" if region == default_region else ""
            quota_count = len(quotas) if quotas else 0

            if error:
                st.markdown(f"**🌐 {region}{is_default}** — ⚠️ {error}")
            elif quota_count > 0:
                active_count = sum(1 for q in quotas if is_model_active(q["TPM"], q["RPM"]))
                st.markdown(
                    f"**🌐 {region}{is_default}** — "
                    f"{quota_count} mô hình ({active_count} hoạt động)"
                )
                df = pd.DataFrame(quotas)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.markdown(f"**🌐 {region}{is_default}** — ⚪ Không có mô hình 4.x")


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
                    f"Vùng mặc định: **{result['default_region']}**"
                )
            st.divider()
            display_result(result)

    # ═══════════════════════════════════════════
    # Tab 2: Kiểm tra hàng loạt
    # ═══════════════════════════════════════════
    with tab2:
        st.markdown("""
        **📄 Định dạng file hỗ trợ:**
        | Loại | Định dạng |
        |------|-----------|
        | **TXT** | Mỗi dòng: `AccessKey\|SecretKey` |
        | **Excel** (.xlsx / .xls) | Cột A = Access Key, Cột B = Secret Key |
        """)

        uploaded = st.file_uploader(
            "📂 Tải file danh sách tài khoản",
            type=["txt", "xlsx", "xls"],
            key="b_file",
        )

        if uploaded and st.button(
            "🚀 Kiểm tra tất cả", type="primary", use_container_width=True, key="b_btn"
        ):
            filename = uploaded.name.lower()
            file_bytes = uploaded.read()

            # Parse file
            if filename.endswith(".txt"):
                content = file_bytes.decode("utf-8", errors="ignore")
                accounts = parse_accounts_txt(content)
            elif filename.endswith((".xlsx", ".xls")):
                accounts = parse_accounts_excel(file_bytes, filename)
            else:
                accounts = []

            if not accounts:
                st.error("❌ Không tìm thấy tài khoản hợp lệ trong file.")
            else:
                st.info(f"📋 Tìm thấy **{len(accounts)} tài khoản** trong file.")
                st.divider()

                # Xử lý hàng loạt — batch 100 tài khoản song song
                BATCH_SIZE = 100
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
                        return idx, check_account(a, s)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=BATCH_SIZE) as pool:
                        futures = [
                            pool.submit(_check, (batch_start + i, cred))
                            for i, cred in enumerate(batch)
                        ]
                        for f in concurrent.futures.as_completed(futures):
                            idx, result = f.result()
                            all_results[idx] = result
                            done_count += 1
                            progress.progress(
                                done_count / total_accounts,
                                text=f"🔄 Hoàn thành {done_count}/{total_accounts} tài khoản…"
                            )

                progress.progress(1.0, text="✅ Hoàn tất tất cả!")

                # ── Bảng tổng kết ──
                st.subheader("📊 Tổng kết")
                summary_rows = []
                for idx, r in enumerate(all_results):
                    if r["status"] == "error":
                        summary_rows.append({
                            "#": idx + 1,
                            "Account ID": "Lỗi xác thực",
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
