try:
    from ChatBot.knowledge_base import build_index
except ImportError:  # pragma: no cover - fallback for direct script execution
    from knowledge_base import build_index


def main():
    chunks = build_index()
    print(f"Indexed {len(chunks)} knowledge chunks.")


if __name__ == "__main__":
    main()
