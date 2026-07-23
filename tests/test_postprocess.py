import unittest

from tiny_vad.postprocess import StreamingVAD, VADPostProcessor, binary_frames_to_segments, segments_to_frame_labels


class PostprocessTest(unittest.TestCase):
    def test_probabilities_to_segments(self):
        pp = VADPostProcessor(
            start_threshold=0.6,
            end_threshold=0.4,
            min_speech_ms=20,
            min_silence_ms=20,
            speech_pad_ms=0,
            hop_ms=10,
        )
        segments = pp.probabilities_to_segments([0.1, 0.7, 0.8, 0.2, 0.2, 0.1])
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0].start, 0.01)
        self.assertAlmostEqual(segments[0].end, 0.03)

    def test_streaming_events(self):
        pp = VADPostProcessor(start_threshold=0.6, end_threshold=0.4, min_silence_ms=20, hop_ms=10)
        vad = StreamingVAD(pp)
        events = [vad.update(p) for p in [0.1, 0.7, 0.8, 0.2, 0.2]]
        self.assertEqual(events[1]["event"], "start")
        self.assertEqual(events[-1]["event"], "end")

    def test_frame_segment_round_trip(self):
        segments = binary_frames_to_segments([0, 1, 1, 0], hop_ms=10)
        labels = segments_to_frame_labels(segments, 4, hop_ms=10)
        self.assertEqual(labels.tolist(), [0, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()

