"""Exercise the local app and refresh its README preview."""

import os

from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 980})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("DEMO_URL", "http://127.0.0.1:18103/"))
    page.wait_for_selector("#resolve")
    page.evaluate("document.fonts.ready")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    page.screenshot(path="docs/preview.png")
    page.locator("#resolve").click()
    page.locator("#filter").select_option(label="Resolved")
    assert page.locator("#count").inner_text() == "1"
    page.locator("#policyTab").click()
    assert page.locator("#report").is_visible()
    page.locator("#add").click()
    page.locator("#input").fill("I never received the card\nI need my PIN")
    page.locator("#submit").click()
    page.wait_for_selector("dialog", state="hidden")
    assert page.locator("#count").inner_text() == "10"
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    assert not errors, errors
    assert not page.locator("#err").is_visible()
    browser.close()
