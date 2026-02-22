import argparse
from config import driver
from pipeline import graph_rag

# ================================================
# ENTRY POINT
# ================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="GraphRAG Q&A")
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        help="Start interactive mode to enter questions one at a time."
    )
    args = parser.parse_args()

    if args.interactive:
        print("Interactive mode. Type 'exit' or 'quit' to stop.")
        print("=" * 60)
        while True:
            try:
                question = input("\nYour question: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not question:
                continue
            if question.lower() in ("exit", "quit"):
                print("Exiting.")
                break
            answer = graph_rag(question)
            print("\nANSWER:")
            print(answer)
            print("\n" + "=" * 60)
    else:
        questions = [
            "How many researchers from US Universities are working on Agriculture and have an h_index above 10?",
            "Find researchers studying cardiology in Chinese universities",
            "Find authors similar to Wei Wu and what they research",
        ]

        for q in questions:
            answer = graph_rag(q)
            print("\nANSWER:")
            print(answer)
            print("\n" + "=" * 60)

    driver.close()
