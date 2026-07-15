from candidate_pipeline import build_summary, search_candidates


while True:
    print("\n\n----------------")
    question = input("Please enter your question (or type 'exit' to quit): ")
    print("\n\n")

    if question.strip().lower() == "exit":
        break

    result = search_candidates(question)
    print("Requirements:")
    print(result["requirements"])
    print("\nTop candidates:")
    for candidate in result["candidates"][:5]:
        print(
            f"- {candidate['candidate_id']} | {candidate['job_role']} | "
            f"Score: {candidate['score']} | "
            f"Experience: {candidate['experience_level']}"
        )
    print("\nSummary:")
    print(build_summary(question, result["candidates"]))
