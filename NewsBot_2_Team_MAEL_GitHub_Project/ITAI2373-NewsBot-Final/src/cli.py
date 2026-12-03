"""Command-line demonstration using the same trained modules as the notebook."""
import argparse
import json
from pathlib import Path
from src.pipeline import build_system
from src.conversation.response_generator import format_response


def main(argv=None):
    parser = argparse.ArgumentParser(description='NewsBot 2.0 modular demonstration')
    parser.add_argument('--dataset', required=True, help='Path to BBC News Train.csv or archive')
    parser.add_argument('--question', default='positive tech news', help='Natural-language search query')
    parser.add_argument('--article-file', help='Optional UTF-8 article for complete analysis')
    parser.add_argument('--embeddings', action='store_true', help='Load MiniLM instead of TF-IDF search')
    args = parser.parse_args(argv)
    system, assistant, train, test = build_system(args.dataset, prefer_embeddings=args.embeddings)
    print('Training articles:', len(train), '| Held-out test:', len(test))
    print(format_response(assistant.ask(args.question)))
    if args.article_file:
        text = Path(args.article_file).read_text(encoding='utf-8')
        print(json.dumps(system.analyze(text), ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
