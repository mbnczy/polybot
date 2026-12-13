"""Orders on protocol-v2 position ids are signed for exchange_v3, EIP-712 version 3 (core/clob_client.py)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from eth_account import Account
from eth_account.messages import encode_typed_data
from polymarket._internal.actions.orders.typed_data import _app_domain_separator, build_order_typed_data
from polymarket._internal.actions.orders.types import OrderDraft, UnsignedOrder
from polymarket._internal.environment import PRODUCTION_CONFIG
from polymarket.clients.secure import SecureClient

import core.clob_client as cc

# Live ids, 2026-12-13: a daily BTC bracket listed 2026-12-06 (refused until this fix),
# and an older reward market whose orders signed fine all along.
V2_ID = "906297889156422722095307888831996647334630027203049895500186619967759712256"
V1_ID = "85368588244706758605594376286699709988311224286099355367032533451873309001846"


def test_v2_ids_are_told_apart_by_their_reserved_bits():
    assert cc.is_v2_position_id(V2_ID) and cc.is_v2_position_id(hex(int(V2_ID)))
    assert not cc.is_v2_position_id(V1_ID)
    assert not cc.is_v2_position_id("") and not cc.is_v2_position_id("not a number")


def _sign(token_id: str, exchange: str):
    acct = Account.create()
    wallet = "0x3bfc05406b16eb3eec686df6c0ab47ba321aa390"
    me = SimpleNamespace(_ctx=SimpleNamespace(environment_config=PRODUCTION_CONFIG, wallet=wallet,
                                              wallet_type="DEPOSIT_WALLET", signer=acct, signer_type="OWNER"))
    draft = OrderDraft(chain_id=137, exchange_address=exchange, expiration=0, funder_address=wallet,
                       offered_amount=4_050_000, order_type="GTC", side="BUY", signer=acct.address,
                       requested_amount=5_000_000, token_id=token_id)
    signed = SecureClient._sign_order(me, draft, post_only=False)
    return acct, signed


def _unsigned(signed, exchange: str) -> UnsignedOrder:
    return UnsignedOrder(chain_id=137, builder=signed.builder, exchange_address=exchange,
                         expiration=signed.expiration, maker=signed.maker, maker_amount=signed.maker_amount,
                         metadata=signed.metadata, order_type=signed.order_type, salt=signed.salt,
                         side=signed.side, signature_type=signed.signature_type, signer=signed.signer,
                         taker_amount=signed.taker_amount, timestamp=signed.timestamp, token_id=signed.token_id)


def _recovered(signed, exchange: str, version: str) -> "tuple[str, bytes, str]":
    sig = bytes.fromhex(signed.signature[2:])
    unsigned = _unsigned(signed, exchange)
    typed = build_order_typed_data(unsigned, protocol_version=version)
    who = Account.recover_message(encode_typed_data(full_message=typed), signature=sig[:65])
    return who, sig[65:], _app_domain_separator(unsigned, protocol_version=version)[2:]


def test_the_patch_is_installed():
    assert getattr(SecureClient._sign_order, "_v2_aware", False)


@pytest.mark.parametrize("draft_exchange", [PRODUCTION_CONFIG.neg_risk_exchange, PRODUCTION_CONFIG.standard_exchange])
def test_a_v2_order_is_signed_for_exchange_v3_version_3(draft_exchange):
    acct, signed = _sign(V2_ID, draft_exchange)
    who, trailer, separator = _recovered(signed, PRODUCTION_CONFIG.exchange_v3, "3")
    assert who == acct.address
    assert trailer.hex().startswith(separator)                  # the POLY_1271 trailer names exchange_v3, v3
    who_old, _, _ = _recovered(signed, draft_exchange, "2")
    assert who_old != acct.address                              # what the CLOB refused before


def test_a_v1_order_keeps_the_sdk_path():
    exchange = PRODUCTION_CONFIG.neg_risk_exchange
    acct, signed = _sign(V1_ID, exchange)
    who, trailer, separator = _recovered(signed, exchange, "2")
    assert who == acct.address and trailer.hex().startswith(separator)
