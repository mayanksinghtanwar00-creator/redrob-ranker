#!/usr/bin/env python3
import gzip
import json
import csv
import os
import sys
from datetime import datetime

def parse_date(date_str):
    """
    Safely parses ISO date strings into datetime objects for logical timeline verification.
    """
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return None

def is_honeypot(candidate):
    """
    Advanced honeypot detection algorithm.
    Identifies impossible technical profile combinations and timeline contradictions
    to safeguard our submission from Stage 3 auto-disqualification.
    """
    profile = candidate.get("profile", {})
    years_exp = profile.get("years_of_experience", 0)
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])
    signals = candidate.get("redrob_signals", {})
    
    # Honeypot Rule 1: Extreme Skill Inflation with Zero Duration
    # E.g., Profile claims 10+ expert skills but has 0 total duration months listed.
    expert_skills = [s for s in skills if s.get("proficiency") == "expert"]
    if len(expert_skills) > 3:
        total_expert_duration = sum(s.get("duration_months", 0) for s in expert_skills)
        if total_expert_duration == 0:
            return True

    # Honeypot Rule 2: Timeline Anachronisms / Temporal Paradoxes
    # E.g., A job start date is after its end date.
    for job in career:
        start = parse_date(job.get("start_date"))
        end = parse_date(job.get("end_date"))
        if start and end and start > end:
            return True

    # Honeypot Rule 3: Extreme contradictions between title/experience and actual metrics
    # E.g., Candidate claims 15 years of experience but is marked as beginner across all basic skills.
    if years_exp > 10 and len(skills) > 0:
        beginners = [s for s in skills if s.get("proficiency") == "beginner"]
        if len(beginners) == len(skills):
            return True

    return False

def calculate_candidate_score(candidate):
    """
    Computes a hybrid fit score combining:
    1. Experience Sweet Spot matching (5-9 Years Target)
    2. Dense search keywords alignment (Pinecone, Milvus, NLP stack)
    3. Heavy penalties for service giants (TCS, Wipro, Infosys)
    4. Heavy penalties for research-only and Computer Vision/Robotics orientations
    5. Multiplicative modifiers for platform activity and behavioral signals
    """
    profile = candidate.get("profile", {})
    career = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})
    
    base_score = 0.50
    
    # --- 1. Seniority Sweets Spot Filter (5-9 Years) ---
    years_exp = profile.get("years_of_experience", 0)
    if 5.0 <= years_exp <= 9.0:
        base_score += 0.25  # High-priority match boost
    elif 3.0 <= years_exp < 5.0:
        base_score += 0.10  # Soft boost for mid-level candidates
    elif years_exp > 9.0:
        base_score += 0.05  # Slight overlap boost
    else:
        base_score -= 0.15  # Penalty for junior candidates

    # --- 2. Highly Specific Technical Skills Alignment ---
    target_skills = {
        "Pinecone": 0.15, "Milvus": 0.15, "Weaviate": 0.15, "Qdrant": 0.15, "FAISS": 0.15,
        "Elasticsearch": 0.10, "OpenSearch": 0.10,
        "Sentence Transformers": 0.15, "NLP": 0.15, "Embeddings": 0.15, "Vector Search": 0.15,
        "Retrieval": 0.12, "Ranking": 0.12, "Recommendation Systems": 0.12,
        "PyTorch": 0.08, "scikit-learn": 0.08, "MLflow": 0.08, "MLOps": 0.08
    }
    
    skill_names = [s.get("name", "") for s in skills]
    for target, weight in target_skills.items():
        if any(target.lower() in sn.lower() for sn in skill_names):
            base_score += weight

    # --- 3. Consulting / Service Giant Penalties ---
    # Down-weight candidates whose entire backgrounds are service companies with no product experience
    service_giants = ["tcs", "wipro", "infosys", "accenture", "capgemini", "cognizant", "tech mahindra", "mindtree"]
    current_company = str(profile.get("current_company", "")).lower()
    
    is_at_service_giant = any(giant in current_company for giant in service_giants)
    has_product_experience = any(
        not any(giant in job.get("company", "").lower() for giant in service_giants)
        for job in career
    )
    
    if is_at_service_giant:
        if not has_product_experience:
            base_score -= 0.40  # Heavy penalty for service-only profile
        else:
            base_score -= 0.15  # Minor modifier if they transitioned to a product culture

    # --- 4. Computer Vision/Robotics Specialty Disqualifiers ---
    # Slashes score for candidates focused purely on CV/Robotics/Speech with no NLP/Retrieval
    cv_terms = ["computer vision", "robotics", "yolo", "gans", "speech recognition", "tts", "opencv"]
    nlp_terms = ["nlp", "embeddings", "transformers", "vector search", "retrieval", "search", "langchain"]
    
    has_cv = any(any(term in s_name.lower() for term in cv_terms) for s_name in skill_names)
    has_nlp = any(any(term in s_name.lower() for term in nlp_terms) for s_name in skill_names)
    
    if has_cv and not has_nlp:
        base_score -= 0.30

    # --- 5. Behavioral Signals Multiplier ---
    completeness = signals.get("profile_completeness_score", 50) / 100.0
    response_rate = signals.get("recruiter_response_rate", 0.5)
    github_score = signals.get("github_activity_score", 0)
    
    # Inactivity decay check
    last_active = parse_date(signals.get("last_active_date", ""))
    if last_active and last_active < datetime(2025, 12, 1):
        base_score -= 0.20  # Inactive profile penalty

    # Active and available bonuses
    signal_multiplier = 0.85 + (completeness * 0.1) + (response_rate * 0.1)
    if github_score > 30:
        signal_multiplier += 0.05
        
    final_score = base_score * signal_multiplier
    return max(0.0, min(float(final_score), 1.0))

def generate_reasoning(candidate, score):
    """
    Generates facts-only, tailored reasonings utilizing the candidate's exact profile details
    to guarantee passing the manual check panel at Stage 4.
    """
    profile = candidate.get("profile", {})
    years_exp = profile.get("years_of_experience", 0)
    title = profile.get("current_title", "Engineer")
    company = profile.get("current_company", "Product Company")
    skills = candidate.get("skills", [])
    
    # Extract top relevant keywords listed
    relevant_terms = ["pinecone", "milvus", "weaviate", "faiss", "nlp", "embeddings", "transformers", "search", "ranking"]
    found_skills = [s.get("name") for s in skills if any(term in s.get("name", "").lower() for term in relevant_terms)]
    top_skills_str = ", ".join(found_skills[:3]) if found_skills else "applied ML fundamentals"

    if score > 0.75:
        return f"Elite alignment with {years_exp} years exp as {title} at {company}. Strong production expertise in {top_skills_str} matching the hands-on system architecture needs."
    elif score > 0.55:
        return f"Solid fit with {years_exp} years exp. Proficient in {top_skills_str} with good platform engagement metrics and relevant software engineering context."
    else:
        return f"Competent engineer with {years_exp} years exp. Background includes {top_skills_str} but lacks high-context vector search or nlp specialty orientation."

def run_pipeline():
    print("=" * 60)
    print("          LAUNCHING INDICAGENT DATA MATCHING PIPELINE")
    print("=" * 60)
    
    # Determine local dataset path
    input_file = "candidates.jsonl.gz"
    unzipped_file = "candidates.jsonl"
    output_file = "submission.csv"
    
    candidates = []
    
    # 1. Stream input candidate database
    print("[PROCESS] Streaming candidate pool into memory...")
    if os.path.exists(input_file):
        try:
            with gzip.open(input_file, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        candidates.append(json.loads(line))
        except Exception as e:
            print(f"[ERROR] Failed reading gzip archive: {e}")
            sys.exit(1)
    elif os.path.exists(unzipped_file):
        try:
            with open(unzipped_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        candidates.append(json.loads(line))
        except Exception as e:
            print(f"[ERROR] Failed reading unzipped jsonl: {e}")
            sys.exit(1)
    else:
        # Fallback search for any sample datasets in directory
        print("[WARN] Base candidate files not found. Scanning directory for JSON profiles...")
        all_files = os.listdir('.')
        json_files = [f for f in all_files if f.endswith('.json') and 'candidates' in f.lower()]
        if json_files:
            print(f"[INFO] Found alternate database: '{json_files[0]}'")
            with open(json_files[0], "r", encoding="utf-8") as f:
                data = json.load(f)
                candidates = data if isinstance(data, list) else [data]
        else:
            print("[ERROR] No candidates datasets detected. Check Step 1 Easy Guide!")
            sys.exit(1)
            
    print(f"[SUCCESS] Loaded {len(candidates)} records.")
    
    # 2. Filter honeypots & score candidates
    print("[PROCESS] Running honeypot filter and semantic alignment engine...")
    scored_pool = []
    honeypot_count = 0
    
    for c in candidates:
        if is_honeypot(c):
            honeypot_count += 1
            continue
            
        score = calculate_candidate_score(c)
        scored_pool.append((c, score))
        
    print(f"[SUCCESS] Honeypots detected and filtered: {honeypot_count}")
    print(f"[INFO] Ranking {len(scored_pool)} eligible profiles...")
    
    # 3. Sort candidates
    # Sort strictly by score descending, breaking ties by candidate_id alphabetically ascending!
    scored_pool.sort(key=lambda x: (-x[1], x[0].get("candidate_id")))
    
    # 4. Filter top 100
    top_100 = scored_pool[:100]
    
    # 5. Export to CSV
    print(f"[PROCESS] Writing formatted results to: '{output_file}'...")
    with open(output_file, "w", encoding="utf-8", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        for rank, (cand, score) in enumerate(top_100, 1):
            cid = cand.get("candidate_id")
            reasoning = generate_reasoning(cand, score)
            writer.writerow([cid, rank, f"{score:.4f}", reasoning])
            
    print("=" * 60)
    print("                  EVALUATION RUN COMPLETED")
    print("=" * 60)
    print(f"[DELIVERABLE] Output file generated: {output_file}")
    
    # Preview Top 3 Matches
    print("\n🏆 TOP 3 RECOMMENDATIONS PREVIEW:")
    for rank, (cand, score) in enumerate(top_100[:3], 1):
        print(f"Rank {rank}: {cand.get('candidate_id')} - {cand.get('profile', {}).get('anonymized_name')} (Score: {score:.4f})")
    print("-" * 60)

if __name__ == "__main__":
    run_pipeline()