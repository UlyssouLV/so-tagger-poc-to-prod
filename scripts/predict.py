"""Command-line prediction.

Example: python scripts/predict.py "How do I parse JSON in C#?" --model dl --top-n 3
"""
import argparse

from so_tagger import registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("titles", nargs="+", help="One or more post titles")
    parser.add_argument("--model", choices=registry.MODEL_NAMES, default="ml")
    parser.add_argument("--top-n", type=int, default=3)
    args = parser.parse_args()

    model = registry.get_model(args.model)
    for title, tags in zip(args.titles, model.predict(args.titles, top_n=args.top_n)):
        print(f"\n{title}")
        for tag, score in tags:
            print(f"  {tag:<15} {score:.3f}")


if __name__ == "__main__":
    main()
