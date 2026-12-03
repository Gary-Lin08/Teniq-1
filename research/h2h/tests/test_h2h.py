"""Synthetic, CPU-only protocol regression tests; no real data or network."""
import copy
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from html.parser import HTMLParser
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from h2h.common import SCHEMA, check_pair, load, match, validate
from h2h.score import evaluate, markdown, wilson
from h2h.agreement import agreement, merge
from h2h.import_app import convert


def event(frame, label="B", **extra):
    return dict(frame=frame, label=label, rally_id="r1", **extra)


def doc(events):
    return dict(video="synthetic.mp4", fps=60, events=events)


class ScoringTests(unittest.TestCase):
    def test_joint_match_confusion_tie_and_tolerance(self):
        # Nearest cross-class consumes the only truth before a same-class farther event.
        truth = [event(20, "H")]
        self.assertEqual(match([event(20), event(21, "H")], truth, 60), [(0, 0)])
        self.assertEqual(match([event(20), event(20, "H")], truth, 60), [(1, 0)])
        self.assertEqual(match([event(29, "H")], truth, 60), [(0, 0)])
        self.assertEqual(match([event(30, "H")], truth, 60), [])

    def test_matches_bench_randomized(self):
        spec = importlib.util.spec_from_file_location("benchmark", ROOT/"bench/event_score.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import random
        rng = random.Random(9)
        for _ in range(40):
            truth = [event(rng.randrange(100), rng.choice(["H", "B"]), tags=rng.choice([[], ["dead"]])) for _ in range(12)]
            pred = [event(rng.randrange(100), rng.choice(["H", "B"])) for _ in range(13)]
            expected = module.score_clip([(e['frame'], e['label']) for e in pred],
                                         [(e['frame'], e['label'], set(e['tags'])) for e in truth], 60, exclude=('dead',))
            from h2h.score import detect
            rows = detect(pred, truth, match(pred, truth, 60), lambda e: 'dead' not in e.get('tags', []), 100, 0)
            for label in ('H', 'B'):
                for metric in ('tp', 'fp', 'fn'):
                    self.assertEqual(rows[label][metric], expected[f'{label}_{metric}'])

    def test_full_fixture_metrics(self):
        truth = load(ROOT/'h2h/tests/truth.json')
        a = load(ROOT/'h2h/tests/system_a.json')
        b = load(ROOT/'h2h/tests/system_b.json')
        report = evaluate(truth, a, b, 100)
        main = report['systems']['A']['detection']['main']
        self.assertEqual((main['H']['tp'], main['H']['fp'], main['H']['fn']), (5, 1, 0))
        self.assertEqual((main['B']['tp'], main['B']['fp'], main['B']['fn']), (4, 0, 1))
        self.assertAlmostEqual(main['H']['precision']['value'], 5/6)
        self.assertAlmostEqual(main['H']['f1'], 10/11)
        self.assertIsNotNone(main['H']['f1_ci95'])
        c = report['systems']['A']['calls']['main']
        self.assertEqual(c['10']['accuracy']['n'], 2)
        self.assertEqual(c['10']['accuracy']['value'], .5)
        self.assertEqual(c['10']['false_out'], 1)
        self.assertEqual(c['30']['accuracy']['n'], 4)
        self.assertEqual(c['30']['false_in'], 1)
        self.assertEqual(c['30']['missing_or_abstained'], 1)
        self.assertAlmostEqual(report['systems']['A']['speed']['mae_kmh'], 5)
        self.assertIsNotNone(report['systems']['A']['speed']['ci95'])
        self.assertEqual(report['paired']['30']['a_only_correct'], 0)
        self.assertEqual(report['paired']['30']['b_only_correct'], 3)
        self.assertFalse(report['paired']['30']['claim_allowed'])
        self.assertNotIn(' wins ', markdown(report))
        for stroke in SCHEMA['strokes']:
            self.assertGreater(report['systems']['A']['detection']['stroke:'+stroke]['H']['tp'], 0)
        self.assertEqual(report['systems']['A']['detection']['tag:serve']['H']['tp'], 1)

    def test_wilson_bootstrap_reproducible_and_missing_rallies(self):
        lo, hi = wilson(50, 100)
        self.assertAlmostEqual(lo, .4038315, places=6)
        self.assertAlmostEqual(hi, .5961685, places=6)
        self.assertIsNone(wilson(0, 0))
        truth = doc([event(10, 'H'), dict(frame=100,label='H',rally_id='r2')])
        r = evaluate(truth, copy.deepcopy(truth), doc([]), 100)
        self.assertEqual(r, evaluate(truth, copy.deepcopy(truth), doc([]), 100))
        truth['events'][0].pop('rally_id')
        r = evaluate(truth, copy.deepcopy(truth), doc([]), 100)
        self.assertIsNone(r['systems']['A']['detection']['main']['H']['f1_ci95'])
        self.assertTrue(r['warnings'])

    def test_sample_gate_and_mcnemar(self):
        for n in (99, 100):
            truth = doc([event(i*30, call='in', distance_band='0-10 cm', call_source='line_camera') for i in range(n)])
            a, b = copy.deepcopy(truth), copy.deepcopy(truth)
            for e in b['events']:
                e['call'] = 'out'
            r = evaluate(truth, a, b, 100)
            self.assertEqual(r['paired']['10']['claim_allowed'], n>=100)
            self.assertLess(r['paired']['10']['mcnemar_exact_p'], .05)
            self.assertEqual(' wins ' in markdown(r), n>=100)

    def test_abstention_and_unjudgeable_excluded(self):
        t = doc([event(30,call='cannot tell',distance_band='0-10 cm'),event(60,call='in',distance_band='0-10 cm')])
        p = doc([event(60,call='cannot tell')])
        r = evaluate(t,p,p,100)
        c = r['systems']['A']['calls']['main']['10']
        self.assertEqual(c['accuracy']['n'], 1)
        self.assertEqual(c['missing_or_abstained'], 1)
        self.assertEqual(c['accuracy']['correct'], 0)
        self.assertEqual(c['false_out'], 0)

    def test_tag_exclusion_after_matching(self):
        t = doc([event(20,'H',tags=['dead']),event(22,'H')])
        p = doc([event(20,'H')])
        r = evaluate(t,p,p,100)['systems']['A']['detection']
        self.assertEqual(r['main']['H']['tp'],0)
        self.assertEqual(r['main']['H']['fn'],1)
        self.assertEqual(r['main']['H']['fp'],0)
        self.assertEqual(r['tag:dead']['H']['tp'],1)

    def test_validation_and_timebase(self):
        for e in [dict(frame=-1,label='B'),dict(frame=1.5,label='B'),dict(frame=1,label='bad'),dict(frame=1,label='B',call='maybe')]:
            with self.assertRaises(ValueError):
                validate(doc([e]))
        with self.assertRaises(ValueError):
            check_pair(doc([]),dict(fps=30,events=[]))
        with self.assertRaises(ValueError):
            check_pair(doc([]),dict(fps=60,video='other',events=[]))


class AgreementTests(unittest.TestCase):
    def test_adjudication_all_fields_and_missing(self):
        a=doc([event(30,call='in'),event(100,'H')])
        b=doc([event(31,call='out'),event(200,'H')])
        r,_=agreement(a,b)
        self.assertEqual(r['call_agreement']['value'],0)
        self.assertEqual(r['event_agreement']['B']['f1'],1)
        self.assertEqual(len(r['disagreements']),3)
        decisions={'input_hashes':r['input_hashes'],'adjudicator':'third',
                   'decisions':[{'id':'pair:0:0','choose':'event','event':event(30,call='in')},
                                {'id':'a:1','choose':'a'}, {'id':'b:1','choose':'delete'}]}
        merged=merge(a,b,decisions)
        self.assertEqual(len(merged['events']),2)
        self.assertEqual(merged['events'][0]['call'],'in')
        decisions['decisions'].pop()
        with self.assertRaises(ValueError):merge(a,b,decisions)
        decisions['input_hashes']={}
        with self.assertRaises(ValueError):merge(a,b,decisions)

    def test_exact_agreement(self):
        a=doc([event(30,call='cannot tell')])
        r,_=agreement(a,a)
        self.assertEqual(r['disagreements'],[])
        self.assertEqual(r['call_agreement']['n'],0)


class ImportTests(unittest.TestCase):
    def setUp(self):
        self.mapping=json.loads((ROOT/'h2h/examples/app_mapping.json').read_text())
        self.source=ROOT/'h2h/examples/app_synthetic.csv'

    def test_explicit_mapping_and_units(self):
        r=convert(self.source,self.mapping)
        self.assertEqual(r['events'][0]['frame'],60)
        self.assertAlmostEqual(r['events'][0]['speed_kmh'],80.4672)
        self.assertEqual(r['events'][1]['call'],'in')
        self.mapping['time_offset_seconds']=.5
        self.assertEqual(convert(self.source,self.mapping)['events'][0]['frame'],90)

    def test_missing_columns_and_unknown_values_fail(self):
        for mutation in ('mapping','source','enum'):
            m=copy.deepcopy(self.mapping)
            if mutation=='mapping':m['columns'].pop('label')
            if mutation=='source':m['columns']['label']='Nonexistent'
            if mutation=='enum':m['value_maps']['label'].pop('Contact')
            with self.assertRaises(ValueError):convert(self.source,m)

    def test_xlsx_inline_strings_and_multiple_sheet_error(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'h2h/tests') as tmp:
            path=Path(tmp)/'sample.xlsx'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('xl/workbook.xml','<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Shots" sheetId="1" r:id="rId1"/></sheets></workbook>')
                z.writestr('xl/_rels/workbook.xml.rels','<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
                z.writestr('xl/worksheets/sheet1.xml','<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>Frame</t></is></c><c r="B1" t="inlineStr"><is><t>Kind</t></is></c></row><row r="2"><c r="A2"><v>90</v></c><c r="B2" t="inlineStr"><is><t>Landing</t></is></c></row></sheetData></worksheet>')
            mapping={'fps':60,'columns':{'frame':'Frame','label':'Kind'},'required_fields':['label'],
                     'value_maps':{'label':{'Landing':'B'}}}
            r=convert(path,mapping)
            self.assertEqual(r['events'][0]['frame'],90)
            with zipfile.ZipFile(path) as z:
                payload = {n:z.read(n) for n in z.namelist()}
            payload['xl/workbook.xml'] = payload['xl/workbook.xml'].replace(
                b'</sheets>', b'<sheet name="Other" sheetId="2" r:id="rId2"/></sheets>')
            with zipfile.ZipFile(path,'w') as z:
                for name, content in payload.items():z.writestr(name,content)
            with self.assertRaises(ValueError):convert(path,mapping)
            mapping['sheet']='Shots'
            self.assertEqual(convert(path,mapping)['events'][0]['frame'],90)
            payload['xl/worksheets/sheet1.xml']=payload['xl/worksheets/sheet1.xml'].replace(
                b'<c r="A2"><v>90</v></c>', b'<c r="A2"><f>45*2</f></c>')
            with zipfile.ZipFile(path,'w') as z:
                for name, content in payload.items():z.writestr(name,content)
            with self.assertRaises(ValueError):convert(path,mapping)

    def test_bad_mapping_options_fail(self):
        for key, value in [('typo',True),('frame_origin',.5),('speed_to_kmh',0),('time_offset_seconds',float('nan'))]:
            mapping=copy.deepcopy(self.mapping)
            mapping[key]=value
            with self.assertRaises(ValueError):convert(self.source,mapping)


class HtmlTests(unittest.TestCase):
    def test_well_formed_and_shared_contract(self):
        html=(ROOT/'h2h/label.html').read_text()
        class NestingParser(HTMLParser):
            void = {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}
            def __init__(self):
                super().__init__()
                self.stack=[]
            def handle_starttag(self,tag,attrs):
                if tag not in self.void:self.stack.append(tag)
            def handle_endtag(self,tag):
                if not self.stack or self.stack.pop()!=tag:raise ValueError('Unbalanced HTML '+tag)
        nesting=NestingParser()
        nesting.feed(html)
        self.assertEqual(nesting.stack,[])
        tree=etree.fromstring(html.encode(),etree.HTMLParser())
        self.assertEqual(tree.tag,'html')
        ids=tree.xpath('//@id')
        self.assertEqual(len(ids),len(set(ids)))
        schema=json.loads(re.search(r'const EXPORT_SCHEMA = (\{.*?\});',html).group(1))
        self.assertEqual(schema,SCHEMA)
        self.assertNotRegex(html,r'<(?:script|link|img)[^>]+(?:src|href)=["\']https?://')
        js=re.search(r'<script>(.*?)</script>',html,re.S).group(1)
        for id_ in re.findall(r"\$\('([^']+)'\)",js):
            self.assertIn(id_,ids)

    def test_headless_js_export_and_line_link(self):
        process=subprocess.run(['node',str(ROOT/'h2h/tests/browser_smoke.js'),str(ROOT/'h2h/label.html')],
                               text=True,capture_output=True,timeout=8,check=True)
        result=json.loads(process.stdout)
        validate(result['document'])
        self.assertEqual(result['schema'],SCHEMA)
        self.assertEqual(result['document']['events'],result['autosave']['events'])
        e=result['document']['events'][1]
        self.assertEqual(e['frame'],90)
        self.assertEqual(e['call'],'out')
        self.assertEqual(e['line_observations'][0]['frame'],240)
        # Export is directly consumable by the scorer without conversion.
        report=evaluate(result['document'],result['document'],result['document'],100)
        self.assertEqual(report['systems']['A']['calls']['main']['10']['accuracy']['value'],1)


if __name__=='__main__':
    unittest.main()
