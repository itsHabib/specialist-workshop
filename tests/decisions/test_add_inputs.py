from copy import deepcopy
import unittest

from decision_workshop.table import add_inputs, read_table


class AddInputsTests(unittest.TestCase):
    def setUp(self):
        self.project = read_table("Choose a summary", "points",
                                  "id,group,split,current,number:words,value:brief,value:full\n"
                                  "a,one,train,full,20,5,2\n"
                                  "b,two,dev,full,20,,1\n")

    def test_exact_join_in_original_order_keeps_all_other_evidence(self):
        a, b = self.project["cases"]
        b["state"] = a["state"]
        before = deepcopy(self.project)
        header = "id,number:lines,category:kind,boolean:heading"
        result = add_inputs(self.project, f'\ufeff{header}\r\nb,0,"note, draft",FALSE\r\na,2.5,list,true\r\n')
        tabs = header.replace(",", "\t") + "\na\t2.5\tlist\ttrue\nb\t0\tnote, draft\tfalse"
        self.assertEqual(result, add_inputs(self.project, tabs))
        expected = deepcopy(before)
        expected["task"]["features"].update(lines="number", kind="category", heading="boolean")
        expected["cases"][0]["state"] = dict(words=20, lines=2.5, kind="list", heading=True)
        expected["cases"][1]["state"] = dict(words=20, lines=0, kind="note, draft", heading=False)
        self.assertEqual(result, expected)
        result["task"]["labels"].clear()
        result["cases"][0]["values"].clear()
        self.assertEqual(self.project, before)

    def test_rejects_outcomes_metadata_and_ambiguous_names(self):
        for header in ("id", "ID,number:x", "group,number:x", "id,x", "id,text:x", "id,number:",
                       "id,value:brief", "id,category:value:full", "id,number:ＶＡＬＵＥＳ",
                       "id,number:group", "id,number:split", "id,number:Current", "id,number:id",
                       "id,number:words", "id,number:ＷＯＲＤＳ", "id,number:x,category:X",
                       "id,number:Line  count,number:line count"):
            cells = ",1" * header.count(",")
            with self.subTest(header=header), self.assertRaises(ValueError):
                add_inputs(self.project, f"{header}\na{cells}\nb{cells}")

    def test_invalid_rows_fail_atomically(self):
        before = deepcopy(self.project)
        prefix = "id,number:lines\na,1\n"
        bad = [None, "", "\ufeff", 'id,"number:lines', "id,category:kind\na,list\nb,  ",
               "id,boolean:heading\na,true\nb,yes", "id,category:kind\na,list\nb," + "x" * 4097]
        bad += [prefix + tail for tail in ("", "a,2", "b,2\nb,3", "c,2", "B,2", " b,2", ",2",
                                           "b", "b,2,3", "b,", "b,NaN", "b,1e999", 'b,"2', f"b,{2**53}")]
        for text in bad:
            with self.subTest(text=str(text)[:80]), self.assertRaises(ValueError):
                add_inputs(self.project, text)
            self.assertEqual(self.project, before)

    def test_validate_the_original_and_combined_project(self):
        def sheet(n):
            headers = "".join(f",number:x{i}" for i in range(n))
            return f"id{headers}\na{',1' * n}\nb{',2' * n}"

        self.assertEqual(len(add_inputs(self.project, sheet(23))["task"]["features"]), 24)
        with self.assertRaisesRegex(ValueError, "24"):
            add_inputs(self.project, sheet(24))
        with self.assertRaisesRegex(ValueError, "1000"):
            add_inputs(dict(self.project, cases=[{}] * 1001), sheet(1))
        with self.assertRaises(ValueError):
            add_inputs(dict(self.project, cases=[]), "id,number:lines")
        for change in ({"split": "check"}, {"group": "ONE"}, {"state": {"words": 20, "x0": 8}}):
            data = deepcopy(self.project)
            data["cases"][1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                add_inputs(data, sheet(1))
        self.project["task"]["features"]["Words"] = "number"
        for case in self.project["cases"]:
            case["state"]["Words"] = 20
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            add_inputs(self.project, sheet(1))
