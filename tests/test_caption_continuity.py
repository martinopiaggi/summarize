from summarizer.api import chunk_text, extract_and_clean_chunks


def test_split_caption_keeps_its_time_before_the_next_caption():
    text = "00:01:00 " + "word " * 120 + "\n00:02:00 next caption"
    chunks = extract_and_clean_chunks(text, 500)

    assert [time for time, _ in chunks] == ["00:01:00", "00:01:00"]
    assert chunks[1][1].startswith("word ")
    assert chunks[1][1].endswith("\n00:02:00 next caption")
    assert [body for _, body in chunks] == [part.strip() for part in chunk_text(text, 500)]
    assert all(len(body) <= 500 for _, body in chunks)


def test_each_split_caption_carries_its_own_time_to_the_next_chunk():
    text = "\n".join([
        "00:01:00 " + "word " * 120,
        "[00:02:00] " + "b" * 300 + ". " + "c" * 300,
        "00:03:00 next caption",
        "00:04:00 " + "d" * 300,
    ])
    chunks = extract_and_clean_chunks(text, 500)

    assert "\n[00:02:00]" in chunks[1][1]
    assert chunks[2][1] == "c" * 300 + "\n00:03:00 next caption"
    assert [time for time, _ in chunks] == ["00:01:00", "00:01:00", "00:02:00", "00:04:00"]


def test_leading_text_on_a_new_line_is_not_a_split_caption():
    text = "00:01:00 " + "x" * 490 + "\nIntroduction\n00:02:00 next caption"
    chunks = extract_and_clean_chunks(text, 500)

    assert chunks[1] == ("00:02:00", "Introduction\n00:02:00 next caption")
