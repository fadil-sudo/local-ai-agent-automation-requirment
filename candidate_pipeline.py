from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from vector import candidate_df, get_retriever

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama.llms import OllamaLLM
except ImportError:  # pragma: no cover - optional dependency
    ChatPromptTemplate = None
    OllamaLLM = None


EXPERIENCE_ORDER = {"entry": 0, "mid": 1, "senior": 2}
DEFAULT_ROLE_SKILLS = {
    "ai engineer": ["python", "machine learning", "nlp", "langchain", "rag"],
    "data scientist": ["python", "sql", "machine learning", "tensorflow", "pandas"],
    "frontend developer": ["html", "css", "javascript", "react"],
    "backend developer": ["java", "spring", "sql", "rest api"],
    "full stack python developer": ["python", "django", "javascript", "react"],
    "full stack java developer": ["java", "spring", "angular", "aws"],
    "devops engineer": ["kubernetes", "docker", "aws", "ci/cd"],
    "blockchain developer": ["solidity", "ethereum", "javascript", "blockchain"],
    "mobile developer": ["swift", "ios", "android", "kotlin"],
    "designer": ["figma", "ui/ux", "design", "prototyping"],
}


def parse_requirements(question: str) -> Dict[str, Any]:
    lowered = question.lower()

    requirements: Dict[str, Any] = {
        "job_role": None,
        "experience_level": None,
        "required_skills": [],
        "qualification_keywords": [],
        "raw_question": question,
    }

    if "senior" in lowered:
        requirements["experience_level"] = "Senior"
    elif "mid" in lowered or "middle" in lowered:
        requirements["experience_level"] = "Mid"
    elif "entry" in lowered or "junior" in lowered:
        requirements["experience_level"] = "Entry"

    known_job_roles = [role for role in candidate_df["job_role"].dropna().astype(str).unique()]
    for role in known_job_roles:
        if role.lower() in lowered:
            requirements["job_role"] = role
            break

    known_skills = []
    for skills_text in candidate_df["skills"].dropna().astype(str):
        known_skills.extend([s.strip().lower() for s in skills_text.split(",") if s.strip()])
    known_skills = sorted(set(known_skills), key=len, reverse=True)

    extracted_skills = []
    for skill in known_skills:
        if len(skill) <= 1:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", lowered):
            extracted_skills.append(skill)

    if extracted_skills:
        requirements["required_skills"] = extracted_skills
    elif requirements["job_role"]:
        normalized_role = requirements["job_role"].lower()
        requirements["required_skills"] = DEFAULT_ROLE_SKILLS.get(normalized_role, [])

    qualification_terms = ["phd", "master", "bachelor", "degree", "diploma"]
    for term in qualification_terms:
        if term in lowered:
            requirements["qualification_keywords"].append(term)

    return requirements


def _normalize_skill_set(skills: Any) -> set[str]:
    if not isinstance(skills, str):
        return set()
    return {skill.strip().lower() for skill in skills.split(",") if skill.strip()}


def _build_fallback_documents(question: str, requirements: Dict[str, Any], k: int = 8) -> List[Any]:
    required_skills = set(requirements.get("required_skills", []))
    scored_rows: List[Dict[str, Any]] = []

    for _, row in candidate_df.iterrows():
        candidate_skills = _normalize_skill_set(row.get("skills", ""))
        overlap = required_skills & candidate_skills
        coverage_pct = round((len(overlap) / len(required_skills) * 100), 1) if required_skills else 0.0

        score = 0.0
        reasons: List[str] = []

        if requirements.get("job_role"):
            if requirements["job_role"].lower() in str(row.get("job_role", "")).lower():
                score += 3.0
                reasons.append("job role matches")
            else:
                reasons.append("job role is related")

        if requirements.get("experience_level"):
            candidate_level = str(row.get("experience_level", "")).strip().lower()
            required_level = requirements["experience_level"].lower()
            if candidate_level == required_level:
                score += 2.0
                reasons.append("experience level matches")
            elif EXPERIENCE_ORDER.get(candidate_level, -1) >= EXPERIENCE_ORDER.get(required_level, -1):
                score += 1.0
                reasons.append("experience is at least sufficient")

        if required_skills:
            if overlap:
                score += len(overlap) * 2.0
                score += round(len(overlap) / len(required_skills), 2)
                reasons.append(f"skill overlap: {', '.join(sorted(overlap))}")
            else:
                reasons.append("no required skills matched")

        if requirements.get("qualification_keywords"):
            qualification_text = str(row.get("qualification", "")).lower()
            if any(term in qualification_text for term in requirements["qualification_keywords"]):
                score += 1.0
                reasons.append("qualification aligns")

        scored_rows.append(
            {
                "score": score,
                "row": row,
                "reasons": reasons,
                "coverage_pct": coverage_pct,
                "missing_skills": sorted(required_skills - overlap),
            }
        )

    scored_rows.sort(key=lambda item: item["score"], reverse=True)
    docs: List[Any] = []
    for item in scored_rows[:k]:
        row = item["row"]
        docs.append(
            SimpleNamespace(
                metadata={
                    "candidate_id": int(row["candidate_id"]),
                    "job_role": row["job_role"],
                    "qualification": row["qualification"],
                    "experience_level": row["experience_level"],
                    "skills": row["skills"],
                },
                page_content=(
                    f"ID: {row['candidate_id']}\n"
                    f"Job role: {row['job_role']}\n"
                    f"Qualification: {row['qualification']}\n"
                    f"Experience: {row['experience_level']}\n"
                    f"Skills: {row['skills']}"
                ),
            )
        )
    return docs


def rank_candidates(documents: List[Any], requirements: Dict[str, Any]) -> List[Dict[str, Any]]:
    ranked: List[Dict[str, Any]] = []

    for doc in documents:
        metadata = doc.metadata or {}
        candidate_id = metadata.get("candidate_id")
        if candidate_id is None:
            continue

        row = candidate_df[candidate_df["candidate_id"] == int(candidate_id)]
        if row.empty:
            continue

        candidate = row.iloc[0]
        candidate_skills = _normalize_skill_set(candidate.get("skills", ""))
        required_skills = set(requirements.get("required_skills", []))
        overlap = required_skills & candidate_skills
        coverage_pct = round((len(overlap) / len(required_skills) * 100), 1) if required_skills else 0.0

        score = 0.0
        reasons: List[str] = []

        if requirements.get("job_role"):
            if requirements["job_role"].lower() in str(candidate.get("job_role", "")).lower():
                score += 3.0
                reasons.append("job role matches")
            else:
                reasons.append("job role is related")

        if requirements.get("experience_level"):
            candidate_level = str(candidate.get("experience_level", "")).strip().lower()
            required_level = requirements["experience_level"].lower()
            if candidate_level == required_level:
                score += 2.0
                reasons.append("experience level matches")
            elif EXPERIENCE_ORDER.get(candidate_level, -1) >= EXPERIENCE_ORDER.get(required_level, -1):
                score += 1.0
                reasons.append("experience is at least sufficient")

        if required_skills:
            if overlap:
                score += len(overlap) * 2.0
                score += round(len(overlap) / len(required_skills), 2)
                reasons.append(f"skill overlap: {', '.join(sorted(overlap))}")
            else:
                reasons.append("no required skills matched")

        if requirements.get("qualification_keywords"):
            qualification_text = str(candidate.get("qualification", "")).lower()
            if any(term in qualification_text for term in requirements["qualification_keywords"]):
                score += 1.0
                reasons.append("qualification aligns")

        ranked.append(
            {
                "candidate_id": int(candidate["candidate_id"]),
                "job_role": candidate.get("job_role", ""),
                "qualification": candidate.get("qualification", ""),
                "experience_level": candidate.get("experience_level", ""),
                "skills": candidate.get("skills", ""),
                "score": round(score, 2),
                "coverage_pct": coverage_pct,
                "missing_skills": sorted(required_skills - overlap),
                "reasons": reasons,
                "content": doc.page_content,
            }
        )

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked


def search_candidates(question: str, k: int = 8) -> Dict[str, Any]:
    requirements = parse_requirements(question)
    documents: List[Any] = []

    try:
        retriever = get_retriever(k=k)
        documents = retriever.invoke(question)
    except Exception:
        documents = []

    if not documents:
        documents = _build_fallback_documents(question, requirements, k=k)

    ranked_candidates = rank_candidates(documents, requirements)

    return {
        "question": question,
        "requirements": requirements,
        "candidates": ranked_candidates,
    }


def build_summary(question: str, ranked_candidates: List[Dict[str, Any]]) -> str:
    if not ranked_candidates:
        return "No candidate matched the request from the current dataset."

    top_candidates = ranked_candidates[:5]

    context_lines = []
    for candidate in top_candidates:
        context_lines.append(
            f"- Candidate {candidate['candidate_id']} | {candidate['job_role']} | "
            f"Experience: {candidate['experience_level']} | "
            f"Coverage: {candidate['coverage_pct']}% | "
            f"Skills: {candidate['skills']} | "
            f"Missing: {', '.join(candidate['missing_skills']) if candidate['missing_skills'] else 'none'} | "
            f"Why: {', '.join(candidate['reasons'])}"
        )

    context_text = "\n".join(context_lines)

    if ChatPromptTemplate is None or OllamaLLM is None:
        return (
            "Recommended candidates:\n"
            + context_text
            + "\n\nNote: LLM summary is unavailable, so this is a structured recommendation based on the dataset."
        )

    try:
        model = OllamaLLM(model="llama3.2")
        template = """
You are an HR assistant. Use only the candidate information below.
Do not invent facts or add candidates that are not listed.

Question: {question}

Candidate information:
{candidates}

Return a short recommendation with 3 bullet points and mention the top candidate clearly.
"""
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt | model
        result = chain.invoke({"question": question, "candidates": context_text})
        return str(result)
    except Exception:
        return (
            "Recommended candidates:\n"
            + context_text
            + "\n\nNote: LLM summary could not be generated, so this is the structured recommendation based on the dataset."
        )
