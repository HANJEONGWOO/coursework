#!/usr/bin/env python3
"""Convert the final presentation PDF to PPTX with native English speaker notes.

Slides use full-page PNG images to preserve the PDF layout. Notes remain editable.
Requires pymupdf and python-pptx. Paths are relative to this script.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import pymupdf
from pptx import Presentation
from pptx.util import Pt


SUPPORT = Path(__file__).resolve().parent
ROOT = SUPPORT.parent
PDF = ROOT / 'Oaken_발표_Jeongwoo_Han.pdf'
SCRIPTS = SUPPORT / 'scripts.json'
OUTPUT = ROOT / 'Oaken_발표_Jeongwoo_Han.pptx'
RENDER_SCALE = 3  # 2880 x 1620 pixels for the 960 x 540 point source.


def build():
    source_hash = sha256(PDF.read_bytes()).hexdigest()
    data = json.loads(SCRIPTS.read_text(encoding='utf-8'))
    scripts = data['slides']
    prs = Presentation()
    image_hashes = []

    with pymupdf.open(PDF) as pdf:
        assert len(pdf) == len(scripts) == 19
        assert [s['number'] for s in scripts] == list(range(1, 20))
        width, height = pdf[0].rect.width, pdf[0].rect.height
        prs.slide_width = Pt(width)
        prs.slide_height = Pt(height)
        prs.core_properties.title = 'Oaken — ISCA 2025'
        prs.core_properties.author = data['presenter']
        prs.core_properties.subject = '10-minute paper presentation with English speaker notes'
        prs.core_properties.keywords = 'Oaken, KV cache quantization, ISCA 2025'
        prs.core_properties.comments = (
            'Presentation slides converted from the final PDF as high-resolution images. '
            'English speaker notes come from the 10-minute scripts.json.'
        )

        for page, script in zip(pdf, scripts):
            assert page.rect.width == width and page.rect.height == height
            bitmap = page.get_pixmap(
                matrix=pymupdf.Matrix(RENDER_SCALE, RENDER_SCALE),
                colorspace=pymupdf.csRGB, alpha=False,
            ).tobytes('png')
            image_hashes.append(sha256(bitmap).hexdigest())
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            picture = slide.shapes.add_picture(
                BytesIO(bitmap), 0, 0,
                width=prs.slide_width, height=prs.slide_height,
            )
            picture.name = f"Slide {script['number']:02d} — {script['title']}"
            picture._element.nvPicPr.cNvPr.set(
                'descr', f"Slide {script['number']} of 19: {script['title']}"
            )
            # Native notes BODY placeholder: visible in Notes / Presenter View.
            notes = slide.notes_slide.notes_text_frame
            if notes is None:
                raise RuntimeError(f"No native notes placeholder for slide {script['number']}")
            notes.text = script['en']
            for paragraph in notes.paragraphs:
                paragraph.font.name = 'Arial'
                paragraph.font.size = Pt(14)
            if script['number'] == 1:
                (SUPPORT / '미리보기' / 'powerpoint_cover.png').write_bytes(bitmap)

    prs.save(OUTPUT)
    validate(scripts, image_hashes, source_hash)


def validate(scripts, image_hashes, source_hash):
    reopened = Presentation(OUTPUT)
    assert len(reopened.slides) == 19
    assert reopened.slide_width * 9 == reopened.slide_height * 16
    for i, (slide, script) in enumerate(zip(reopened.slides, scripts)):
        assert len(slide.shapes) == 1
        picture = slide.shapes[0]
        assert picture.left == 0 and picture.top == 0
        assert picture.width == reopened.slide_width
        assert picture.height == reopened.slide_height
        assert sha256(picture.image.blob).hexdigest() == image_hashes[i]
        assert picture.image.size == (2880, 1620)
        assert slide.has_notes_slide
        assert slide.notes_slide.notes_text_frame.text == script['en']
    namespaces = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main'}
    with ZipFile(OUTPUT) as archive:
        assert archive.testzip() is None
        notes_files = [name for name in archive.namelist()
                       if name.startswith('ppt/notesSlides/notesSlide') and name.endswith('.xml')]
        assert len(notes_files) == 19
        for name in notes_files:
            root = ET.fromstring(archive.read(name))
            assert root.find('.//p:ph[@type="body"]', namespaces) is not None
    assert sha256(PDF.read_bytes()).hexdigest() == source_hash
    report = '\n'.join([
        'PASS: PowerPoint file opens successfully; ZIP integrity checked.',
        'PASS: 19 slides in original order, with 16:9 aspect ratio.',
        'PASS: Each slide uses a full-page 2880 x 1620 PNG matching the PDF render.',
        'PASS: All 19 native speaker-note bodies exactly match the latest English scripts.',
        'PASS: Original presentation PDF unchanged.',
        f'INFO: Planned talk duration: {sum(s["seconds"] for s in scripts)} seconds.',
        f'INFO: Output: {OUTPUT.name} ({OUTPUT.stat().st_size / 1048576:.2f} MiB).',
        'INFO: Slide content is image-based; speaker notes are editable text.',
        'INFO: Verified package structure and embedded images; desktop PowerPoint rendering not available.',
    ])
    (SUPPORT / 'PowerPoint_검수결과.txt').write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    build()
