"""Regression checks for calibration, abstention and time partitioning."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from auto_engine import (LINES, OUTLINE, camera_intervals, court_features,
                         locate, partition, rally_groups)


class AutomaticAnalysisTests(unittest.TestCase):
    def court(self):
        dst=np.float32([[177, 90], [334, 93], [452,231], [70,228]])
        img=np.full((250,500,3),(62,95,73),np.uint8)
        transform=cv2.getPerspectiveTransform(OUTLINE,dst)
        for segment in LINES:
            a,b=cv2.perspectiveTransform(np.float32([segment]),transform)[0]
            cv2.line(img,tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int)),(220,220,220),2)
        return img,dst

    def test_unknown_court_and_blank(self):
        img,truth=self.court()
        corners,score=locate(*court_features(img))
        self.assertIsNotNone(corners)
        self.assertLess(np.max(np.linalg.norm(corners*[499,249]-truth,axis=1)),7)
        self.assertIsNone(locate(*court_features(img*0))[0])

    def test_cut_and_skip(self):
        img,_=self.court()
        with TemporaryDirectory() as d:
            video=Path(d)/"cut.avi"
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(500,250))
            for frame in [img]*20+[img*0]*20+[img]*20:
                writer.write(frame)
            writer.release()
            duration,_,pieces=camera_intervals(video,lambda _:None)
            self.assertEqual(duration,6.)
            self.assertEqual([p["corners"] is None for p in pieces],[False,True,False])
            self.assertEqual([p["start"] for p in pieces],[0.,2.,4.])

    def test_same_view_edit_and_single_flash(self):
        img,_=self.court()
        first=img.copy()
        second=img.copy()
        cv2.rectangle(first,(160,125),(185,175),(20,40,215),-1)
        cv2.rectangle(second,(295,120),(320,170),(20,40,215),-1)
        second=cv2.add(second,(7,7,7,0))
        flash=cv2.add(first,(95,95,95,0))
        with TemporaryDirectory() as d:
            video=Path(d)/"same_view.avi"
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(500,250))
            for frame in [first]*11+[flash]+[first]*8+[second]*20:
                writer.write(frame)
            writer.release()
            _,_,pieces=camera_intervals(video,lambda _:None)
            self.assertEqual([p["start"] for p in pieces],[0.,2.])
            self.assertTrue(all(p["corners"] is not None for p in pieces))

    def test_cropped_club_fixture_requires_no_supplied_points(self):
        cuts = set()
        source = Path(__file__).resolve().parent / "sample" / "club60-centered.mp4"
        if not source.is_file():
            self.skipTest("Public release omits real match footage")
        duration, fps, pieces = camera_intervals(source, lambda _: None, detected_cuts=cuts)
        self.assertEqual((duration, fps, cuts), (60., 30., {431, 946, 1410}))
        self.assertEqual([round(piece["start"]*fps) for piece in pieces], [0, 431, 946, 1410])
        self.assertEqual(pieces[-1]["end"], duration)
        reference = np.array([[498, 490], [866, 490], [981, 544], [402, 544]])
        for piece in pieces:
            self.assertEqual(piece["calibration_kind"], "shorts")
            error = np.linalg.norm(np.array(piece["corners"])*[1279, 719]-reference, axis=1)
            self.assertLess(error.max(), 8.)

    def test_off_axis_cropped_club_fixture(self):
        source = Path(__file__).resolve().parent / "_验收" / "match3-60s" / "match3-60s.mp4"
        if not source.is_file():
            self.skipTest("Public release omits real match footage")
        cuts = set()
        duration, fps, pieces = camera_intervals(source, lambda _: None, detected_cuts=cuts)
        self.assertEqual((duration, fps, cuts), (60., 30., {225, 354, 678, 1421}))
        self.assertEqual(len(pieces), 5)
        self.assertAlmostEqual(sum(piece["end"]-piece["start"] for piece in pieces), duration)
        # Image checkpoints for the active court, at the detector's 720x405 resolution.
        anchors = np.array([[300, 282], [491, 288], [500, 320], [220, 305]])
        for piece in pieces:
            self.assertTrue(piece["off_axis"])
            pixels = np.array(piece["corners"])*[719, 404]
            self.assertLess(np.linalg.norm(pixels-anchors, axis=1).max(), 12.)

    def test_interval_partition(self):
        samples=[[i/8,[None,None]] for i in range(80)]
        data=dict(samples=samples,hits=[{"t":1.,"player":0},{"t":1.8,"player":1}],
                  ball=[[1.8,10,20,.8]],bounds=[0,9.875])
        pieces=partition(data,0.,10.,.88)
        self.assertEqual([p["kind"] for p in pieces],["court_window","rally_candidate","court_window"])
        self.assertEqual([s for p in pieces for s in p["result"]["samples"]],samples)
        self.assertEqual(rally_groups([{"t":.1,"player":0},{"t":.8,"player":0}]),[])


if __name__=="__main__":
    unittest.main()


