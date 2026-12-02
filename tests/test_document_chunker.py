import re
import unittest

from app.services.document_chunker import DocumentChunker


def word_offsets(text: str) -> list[tuple[int, int]]:
    return [match.span() for match in re.finditer(r"\S+", text)]


def make_chunker(chunk_size: int, overlap: int) -> DocumentChunker:
    return DocumentChunker(chunk_size=chunk_size, overlap=overlap, token_offsets=word_offsets)


class DocumentChunkerTests(unittest.TestCase):
    def test_chunks_by_token_count_with_overlap_and_source_offsets(self) -> None:
        text = "Első mondat árvíztűrő tükörfúrógép. Második mondat pénzügyi szabályról. " * 8
        chunker = make_chunker(chunk_size=12, overlap=3)

        chunks = chunker.chunk_document("szabalyzat.txt", text)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].start_char, 0)
        self.assertEqual(chunks[-1].end_char, len(text.rstrip()))
        for index, chunk in enumerate(chunks):
            with self.subTest(chunk=index):
                self.assertEqual(chunk.document_name, "szabalyzat.txt")
                self.assertEqual(chunk.chunk_index, index)
                self.assertLessEqual(len(word_offsets(chunk.text)), 12)
                self.assertEqual(chunk.text, text[chunk.start_char : chunk.end_char])
                if index:
                    self.assertLessEqual(chunk.start_char, chunks[index - 1].end_char)

        self.assertIn("árvíztűrő tükörfúrógép", "".join(chunk.text for chunk in chunks))

    def test_chunk_size_is_measured_in_tokens_not_characters(self) -> None:
        text = " ".join(["szó"] * 10 + ["hosszúhosszúhosszúhosszúszó"] * 10)
        chunks = make_chunker(chunk_size=10, overlap=0).chunk_document("t.txt", text)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].text, " ".join(["szó"] * 10))
        self.assertEqual(chunks[1].text, " ".join(["hosszúhosszúhosszúhosszúszó"] * 10))

    def test_overlap_repeats_trailing_tokens(self) -> None:
        text = " ".join(f"w{i}" for i in range(20))
        chunks = make_chunker(chunk_size=8, overlap=2).chunk_document("t.txt", text)

        self.assertEqual(chunks[0].text.split()[-2:], chunks[1].text.split()[:2])
        self.assertEqual(chunks[-1].end_char, len(text))
        covered = {word for chunk in chunks for word in chunk.text.split()}
        self.assertEqual(covered, set(text.split()))

    def test_empty_text_returns_no_chunks(self) -> None:
        self.assertEqual(make_chunker(5, 1).chunk_document("empty.txt", " \n\t "), [])

    def test_chunker_rejects_invalid_size_and_overlap(self) -> None:
        for chunk_size, overlap in ((0, 0), (True, 0), (10, -1), (10, 10), (10.5, 0)):
            with self.subTest(chunk_size=chunk_size, overlap=overlap):
                with self.assertRaises(ValueError):
                    make_chunker(chunk_size, overlap)

    def test_chunks_multiple_documents_independently(self) -> None:
        chunker = make_chunker(chunk_size=2, overlap=1)

        chunks = chunker.chunk_documents({"one.txt": "one document here", "two.txt": "second"})

        self.assertEqual(set(chunks), {"one.txt", "two.txt"})
        self.assertTrue(all(chunk.document_name == "one.txt" for chunk in chunks["one.txt"]))
        self.assertEqual([chunk.text for chunk in chunks["two.txt"]], ["second"])


if __name__ == "__main__":
    unittest.main()