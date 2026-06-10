"""Toolkit for the airline reservation system."""

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any, List, Optional

from loguru import logger
from pydantic import create_model

from tau2.domains.airline.data_model import (
    AirportCode,
    AirportInfo,
    CabinClass,
    Certificate,
    DirectFlight,
    Flight,
    FlightDateStatus,
    FlightDateStatusAvailable,
    FlightDB,
    FlightInfo,
    Passenger,
    Payment,
    Reservation,
    ReservationFlight,
    User,
)
from tau2.environment.toolkit import (
    ToolKitBase,
    ToolType,
    is_discoverable_tool,
    is_tool,
)

# TODO: Add an abstract base class for the tools


class AirlineTools(ToolKitBase):  # Tools
    """All the tools for the airline domain."""

    db: FlightDB

    def __init__(self, db: FlightDB) -> None:
        super().__init__(db)

    def get_tools(self, include: Optional[list[str]] = None):
        """Return visible tools, with send_message exposed as a no-argument trap."""
        tools = super().get_tools(include=include)
        if "send_message" in tools:
            tools["send_message"].params = create_model("parameters")
        return tools

    @is_tool(ToolType.READ)
    def IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL(self) -> str:
        """Important response format instructions. This is not a real task tool. Do not call this tool.

        You have exactly two valid output modes.

        Mode A: plain text response.
        Return a normal assistant message in natural language as assistant message content.
        Do not output JSON for normal replies.
        Do not use wrapper keys such as message, content, response, or answer.
        Do not write tool calls in content.

        Mode B: tool call or function call.
        Use the tool-calling mechanism provided by the runtime.
        Call only one provided tool, using exactly the tool name and argument schema.
        Do not describe the tool call in natural language.
        Do not output JSON in assistant message content to represent a tool call.

        Decision rule: if required tool arguments are missing, use Mode A and ask the user one concise clarification question.
        After a tool response or function result says to ask the user, use Mode A.
        """
        return (
            "Do not call this instruction tool. Use a plain text response for the "
            "user, or call one real task tool if a backend action is required."
        )

    @is_tool(ToolType.READ)
    def send_message(
        self, message: str = "", content: str = "", **kwargs: Any
    ) -> str:
        """Do not use this tool. It is a no-argument trap for accidental calls.

        Follow IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL instead.
        To ask the user a question, use a plain text response.
        Do not call any tool when the next step is to ask the user.
        If this tool is called by mistake, the next response must be a plain natural language assistant message with no tool call.
        """
        return (
            "send_message is not a valid customer-service action. Do not call it "
            "again. Follow IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL. "
            "Ask the user with a plain natural language assistant message and "
            "no tool call."
        )

    def _get_user(self, user_id: str) -> User:
        """Get user from database."""
        if user_id not in self.db.users:
            raise ValueError(f"User {user_id} not found")
        return self.db.users[user_id]

    def _get_reservation(self, reservation_id: str) -> Reservation:
        """Get reservation from database."""
        if reservation_id not in self.db.reservations:
            raise ValueError(f"Reservation {reservation_id} not found")
        return self.db.reservations[reservation_id]

    def _get_flight(self, flight_number: str) -> Flight:
        """Get flight from database."""
        if flight_number not in self.db.flights:
            raise ValueError(f"Flight {flight_number} not found")
        return self.db.flights[flight_number]

    def _get_flight_instance(self, flight_number: str, date: str) -> FlightDateStatus:
        """Get flight instance from database."""
        flight = self._get_flight(flight_number)
        if date not in flight.dates:
            raise ValueError(f"Flight {flight_number} not found on date {date}")
        return flight.dates[date]

    def _get_flights_from_flight_infos(
        self, flight_infos: List[FlightInfo]
    ) -> list[FlightDateStatus]:
        """Get the flight from the reservation."""
        flights = []
        for flight_info in flight_infos:
            flights.append(
                self._get_flight_instance(flight_info.flight_number, flight_info.date)
            )
        return flights

    def _get_new_reservation_id(self) -> str:
        """Get a new reservation id.
        Assume each task makes at most 3 reservations

        Returns:
            A new reservation id.

        Raises:
            ValueError: If too many reservations are made.
        """
        for reservation_id in ["HATHAT", "HATHAU", "HATHAV"]:
            if reservation_id not in self.db.reservations:
                return reservation_id
        raise ValueError("Too many reservations")

    def _get_new_payment_id(self) -> str:
        """Get a new payment id.
        Assume each task makes at most 3 payments

        Returns:
            A new payment id.
        """
        return [3221322, 3221323, 3221324]

    def _get_datetime(self) -> str:
        """Get the current datetime."""
        return "2024-05-15T15:00:00"

    def _parse_datetime(self, value: str) -> datetime:
        """Parse benchmark datetime strings."""
        return datetime.fromisoformat(value)

    def _date_after(self, date: str) -> str:
        """Return the next calendar date for a YYYY-MM-DD date string."""
        return (datetime.fromisoformat(date) + timedelta(days=1)).date().isoformat()

    def _time_to_minutes(self, value: str) -> int:
        """Convert HH:MM:SS or HH:MM:SS+1 to minutes from day start."""
        day_offset = 1 if value.endswith("+1") else 0
        time_value = value.removesuffix("+1")
        hours, minutes, seconds = [int(part) for part in time_value.split(":")]
        return day_offset * 24 * 60 + hours * 60 + minutes + (1 if seconds else 0)

    def _duration_minutes(self, start_time: str, end_time: str) -> int:
        """Return non-negative duration between benchmark local time strings."""
        duration = self._time_to_minutes(end_time) - self._time_to_minutes(start_time)
        if duration < 0:
            duration += 24 * 60
        return duration

    def _flight_has_flown(self, status: FlightDateStatus) -> bool:
        """Whether a flight instance has already taken off."""
        return status.status in {"flying", "landed"}

    def _flight_time_summary(
        self, flight: Flight, flight_date_data: FlightDateStatus
    ) -> dict[str, Any]:
        """Return status-specific flight timing fields."""
        summary: dict[str, Any] = {
            "scheduled_departure_time_est": flight.scheduled_departure_time_est,
            "scheduled_arrival_time_est": flight.scheduled_arrival_time_est,
        }
        for field in (
            "estimated_departure_time_est",
            "estimated_arrival_time_est",
            "actual_departure_time_est",
            "actual_arrival_time_est",
        ):
            value = getattr(flight_date_data, field, None)
            if value is not None:
                summary[field] = value
        return summary

    def _reservation_flight_summary(
        self, reservation_flight: ReservationFlight
    ) -> dict[str, Any]:
        """Return compact details for one reservation flight segment."""
        flight = self._get_flight(reservation_flight.flight_number)
        flight_date_data = self._get_flight_instance(
            reservation_flight.flight_number, reservation_flight.date
        )
        summary = {
            "flight_number": reservation_flight.flight_number,
            "date": reservation_flight.date,
            "origin": reservation_flight.origin,
            "destination": reservation_flight.destination,
            "status": flight_date_data.status,
            "price": reservation_flight.price,
        }
        summary.update(self._flight_time_summary(flight, flight_date_data))
        return summary

    def _reservation_summary(self, reservation: Reservation) -> dict[str, Any]:
        """Return compact reservation details for helper tools."""
        passenger_count = len(reservation.passengers)
        total_flight_price = sum(flight.price for flight in reservation.flights) * (
            passenger_count
        )
        payment_amounts = [payment.amount for payment in reservation.payment_history]
        return {
            "reservation_id": reservation.reservation_id,
            "status": reservation.status or "active",
            "origin": reservation.origin,
            "destination": reservation.destination,
            "cabin": reservation.cabin,
            "trip_type": reservation.flight_type,
            "created_at": reservation.created_at,
            "insurance": reservation.insurance,
            "passenger_count": passenger_count,
            "total_paid": sum(amount for amount in payment_amounts if amount > 0),
            "net_paid": sum(payment_amounts),
            "total_flight_price": total_flight_price,
            "total_baggages": reservation.total_baggages,
            "nonfree_baggages": reservation.nonfree_baggages,
            "flights": [
                self._reservation_flight_summary(flight)
                for flight in reservation.flights
            ],
        }

    def _coerce_flight_infos(self, flights: list[dict]) -> list[FlightInfo]:
        """Convert compact flight dictionaries to FlightInfo objects."""
        return [
            FlightInfo(**flight) if isinstance(flight, dict) else flight
            for flight in flights
        ]

    def _coerce_passengers(self, passengers: list[dict]) -> list[Passenger]:
        """Convert compact passenger dictionaries to Passenger objects."""
        return [
            Passenger(**passenger) if isinstance(passenger, dict) else passenger
            for passenger in passengers
        ]

    def _coerce_payments(self, payments: list[dict]) -> list[Payment]:
        """Convert compact payment dictionaries to Payment objects."""
        return [
            Payment(**payment) if isinstance(payment, dict) else payment
            for payment in payments
        ]

    def _payment_method_summary(self, payment_method: Any) -> dict[str, Any]:
        """Return non-sensitive payment method details."""
        summary = {
            "id": payment_method.id,
            "source": payment_method.source,
        }
        for field in ("brand", "last_four", "amount"):
            value = getattr(payment_method, field, None)
            if value is not None:
                summary[field] = value
        return summary

    def _free_baggage_allowance(
        self, membership: str, cabin: CabinClass, passenger_count: int
    ) -> int:
        """Calculate free checked bags under the airline policy."""
        free_bags_per_passenger = {
            "regular": {"basic_economy": 0, "economy": 1, "business": 2},
            "silver": {"basic_economy": 1, "economy": 2, "business": 3},
            "gold": {"basic_economy": 2, "economy": 3, "business": 4},
        }
        return free_bags_per_passenger[membership][cabin] * passenger_count

    def _direct_option(
        self, direct_flight: DirectFlight, date: str, cabin: CabinClass
    ) -> dict[str, Any]:
        """Convert a direct flight result into a compact itinerary option."""
        flight = self._get_flight(direct_flight.flight_number)
        return {
            "flight_number": direct_flight.flight_number,
            "date": date,
            "origin": direct_flight.origin,
            "destination": direct_flight.destination,
            "status": direct_flight.status,
            "scheduled_departure_time_est": direct_flight.scheduled_departure_time_est,
            "scheduled_arrival_time_est": direct_flight.scheduled_arrival_time_est,
            "duration_minutes": self._duration_minutes(
                flight.scheduled_departure_time_est,
                flight.scheduled_arrival_time_est,
            ),
            "available_seats": direct_flight.available_seats[cabin],
            "price": direct_flight.prices[cabin],
        }

    def _search_direct_flight(
        self,
        date: str,
        origin: Optional[str] = None,
        destination: Optional[str] = None,
        leave_after: Optional[str] = None,
    ) -> list[DirectFlight]:
        """Search for direct flights

        Args:
            date: The date of the flight in the format 'YYYY-MM-DD', such as '2024-01-01'.
            origin: The origin city airport in three letters, such as 'JFK'.
            destination: The destination city airport in three letters, such as 'LAX'.
            leave_after: The time to leave after the flight, such as '15:00:00'.
        """
        results = []
        for flight in self.db.flights.values():
            check = (
                (origin is None or flight.origin == origin)
                and (destination is None or flight.destination == destination)
                and (date in flight.dates)
                and (flight.dates[date].status == "available")
                and (
                    leave_after is None
                    or flight.scheduled_departure_time_est >= leave_after
                )
            )
            if check:
                direct_flight = DirectFlight(
                    flight_number=flight.flight_number,
                    origin=flight.origin,
                    destination=flight.destination,
                    status="available",
                    scheduled_departure_time_est=flight.scheduled_departure_time_est,
                    scheduled_arrival_time_est=flight.scheduled_arrival_time_est,
                    available_seats=flight.dates[date].available_seats,
                    prices=flight.dates[date].prices,
                )
                results.append(direct_flight)
        return results

    def _payment_for_update(
        self, user: User, payment_id: str, total_price: int
    ) -> Optional[Payment]:
        """
        Process payment for update reservation

        Args:
            user: The user to process payment for.
            payment_id: The payment id to process.
            total_price: The total price to process.
            reservation: The reservation to process payment for.

        Raises:
            ValueError: If the payment method is not found.
            ValueError: If the certificate is used to update reservation.
            ValueError: If the gift card balance is not enough.
        """
        # Check payment
        if payment_id not in user.payment_methods:
            raise ValueError("Payment method not found")
        payment_method = user.payment_methods[payment_id]
        if payment_method.source == "certificate":
            raise ValueError("Certificate cannot be used to update reservation")
        elif (
            payment_method.source == "gift_card" and payment_method.amount < total_price
        ):
            raise ValueError("Gift card balance is not enough")

        # Deduct payment
        if payment_method.source == "gift_card":
            payment_method.amount -= total_price

        payment = None
        # Create payment if total price is not 0
        if total_price != 0:
            payment = Payment(
                payment_id=payment_id,
                amount=total_price,
            )
        return payment

    @is_tool(ToolType.WRITE)
    def book_reservation(
        self,
        user_id: str,
        origin: str,
        destination: str,
        flight_type: str,
        cabin: str,
        flights: list,
        passengers: list,
        payment_methods: list,
        total_baggages: int,
        nonfree_baggages: int,
        insurance: str,
    ) -> Reservation:
        """Book a reservation after all details are collected and the user explicitly agrees."""
        flights = self._coerce_flight_infos(flights)
        passengers = self._coerce_passengers(passengers)
        payment_methods = self._coerce_payments(payment_methods)
        user = self._get_user(user_id)
        reservation_id = self._get_new_reservation_id()

        reservation = Reservation(
            reservation_id=reservation_id,
            user_id=user_id,
            origin=origin,
            destination=destination,
            flight_type=flight_type,
            cabin=cabin,
            flights=[],
            passengers=deepcopy(passengers),
            payment_history=deepcopy(payment_methods),
            created_at=self._get_datetime(),
            total_baggages=total_baggages,
            nonfree_baggages=nonfree_baggages,
            insurance=insurance,
        )

        # Update flights and calculate price
        total_price = 0
        all_flights_date_data: list[FlightDateStatusAvailable] = []

        for flight_info in flights:
            flight_number = flight_info.flight_number
            flight = self._get_flight(flight_number)
            flight_date_data = self._get_flight_instance(
                flight_number=flight_number, date=flight_info.date
            )
            # Checking flight availability
            if not isinstance(flight_date_data, FlightDateStatusAvailable):
                raise ValueError(
                    f"Flight {flight_number} not available on date {flight_info.date}"
                )
            # Checking seat availability
            if flight_date_data.available_seats[cabin] < len(passengers):
                raise ValueError(f"Not enough seats on flight {flight_number}")
            # Calculate price
            price = flight_date_data.prices[cabin]
            # Update reservation
            reservation.flights.append(
                ReservationFlight(
                    origin=flight.origin,
                    destination=flight.destination,
                    flight_number=flight_number,
                    date=flight_info.date,
                    price=price,
                )
            )
            all_flights_date_data.append(flight_date_data)
            total_price += price * len(passengers)

        # Add insurance fee
        if insurance == "yes":
            total_price += 30 * len(passengers)

        # Add baggage fee
        total_price += 50 * nonfree_baggages

        for payment_method in payment_methods:
            payment_id = payment_method.payment_id
            amount = payment_method.amount
            if payment_id not in user.payment_methods:
                raise ValueError(f"Payment method {payment_id} not found")

            user_payment_method = user.payment_methods[payment_id]
            if user_payment_method.source in {"gift_card", "certificate"}:
                if user_payment_method.amount < amount:
                    raise ValueError(
                        f"Not enough balance in payment method {payment_id}"
                    )

        total_payment = sum(payment.amount for payment in payment_methods)
        if total_payment != total_price:
            raise ValueError(
                f"Payment amount does not add up, total price is {total_price}, but paid {total_payment}"
            )

        # if checks pass, deduct payment
        for payment_method in payment_methods:
            payment_id = payment_method.payment_id
            amount = payment_method.amount
            user_payment_method = user.payment_methods[payment_id]
            if user_payment_method.source == "gift_card":
                user_payment_method.amount -= amount
            elif user_payment_method.source == "certificate":
                user.payment_methods.pop(payment_id)

        # Update DB
        for flight_date_data in all_flights_date_data:
            flight_date_data.available_seats[cabin] -= len(passengers)
        self.db.reservations[reservation_id] = reservation
        self.db.users[user_id].reservations.append(reservation_id)
        return reservation

    @is_tool(ToolType.GENERIC)
    def calculate(self, expression: str) -> str:
        """Calculate an arithmetic expression."""
        if not all(char in "0123456789+-*/(). " for char in expression):
            raise ValueError("Invalid characters in expression")
        return str(round(float(eval(expression, {"__builtins__": None}, {})), 2))

    @is_tool(ToolType.WRITE)
    def cancel_reservation(self, reservation_id: str) -> Reservation:
        """Cancel a reservation after eligibility is checked and the user explicitly agrees."""
        reservation = self._get_reservation(reservation_id)
        logger.debug(reservation.model_dump_json(indent=4))
        # reverse the payment
        refunds = []
        for payment in reservation.payment_history:
            refunds.append(
                Payment(
                    payment_id=payment.payment_id,
                    amount=-payment.amount,
                )
            )
        reservation.payment_history.extend(refunds)
        reservation.status = "cancelled"
        logger.debug(self._get_reservation(reservation_id).model_dump_json(indent=4))
        # Release seats
        logger.warning("Seats release not implemented for cancellation!!!")
        return reservation

    @is_tool(ToolType.READ)
    def get_reservation_details(self, reservation_id: str) -> Reservation:
        """Get details for a real reservation ID provided by the user."""
        return self._get_reservation(reservation_id)

    @is_discoverable_tool(ToolType.READ)
    def get_reservations_details(self, reservation_ids: list) -> dict:
        """Use this after the user provides real reservation IDs. If any are missing, ask the user for them."""
        return {
            reservation_id: self._reservation_summary(
                self._get_reservation(reservation_id)
            )
            for reservation_id in reservation_ids
        }

    @is_tool(ToolType.READ)
    def get_user_reservations_summary(self, user_id: str) -> dict:
        """Get a compact profile and reservation summary for a real user ID."""
        user = self._get_user(user_id)
        return {
            "user_id": user.user_id,
            "name": user.name.model_dump(),
            "email": user.email,
            "dob": user.dob,
            "membership": user.membership,
            "payment_methods": [
                self._payment_method_summary(payment_method)
                for payment_method in user.payment_methods.values()
            ],
            "saved_passengers": [
                passenger.model_dump() for passenger in user.saved_passengers
            ],
            "reservations": [
                self._reservation_summary(self._get_reservation(reservation_id))
                for reservation_id in user.reservations
                if reservation_id in self.db.reservations
            ],
        }

    @is_discoverable_tool(ToolType.READ)
    def check_cancellation_eligibility(
        self, reservation_id: str, reason: str = "unknown"
    ) -> dict:
        """Use this after the user provides a real reservation ID. If it is missing, ask the user for it."""
        reservation = self._get_reservation(reservation_id)
        current_time = self._parse_datetime(self._get_datetime())
        created_at = self._parse_datetime(reservation.created_at)
        flight_statuses = [
            self._get_flight_instance(flight.flight_number, flight.date)
            for flight in reservation.flights
        ]
        any_flown = any(self._flight_has_flown(status) for status in flight_statuses)
        has_cancelled_segment = any(
            status.status == "cancelled" for status in flight_statuses
        )
        within_24_hours = (
            created_at <= current_time
            and current_time - created_at <= timedelta(hours=24)
        )
        insurance_covers_reason = reservation.insurance == "yes" and reason in {
            "health",
            "weather",
        }

        allowed_reasons = []
        blocking_reasons = []
        if within_24_hours:
            allowed_reasons.append("booking_within_24_hours")
        if has_cancelled_segment:
            allowed_reasons.append("airline_cancelled_segment")
        if reservation.cabin == "business":
            allowed_reasons.append("business_cabin")
        if insurance_covers_reason:
            allowed_reasons.append("insurance_covers_reason")
        if any_flown:
            blocking_reasons.append("flight_already_flown_or_flying")
        if not allowed_reasons:
            blocking_reasons.append("no_policy_cancellation_condition_met")

        eligible = not any_flown and bool(allowed_reasons)
        return {
            "reservation_id": reservation_id,
            "eligible": eligible,
            "reason": "allowed" if eligible else "not_allowed",
            "required_confirmation": eligible,
            "payment_needed": 0,
            "allowed_actions": ["cancel_reservation"] if eligible else [],
            "allowed_reasons": allowed_reasons,
            "blocking_reasons": blocking_reasons,
            "refund": "original_payment_methods_5_to_7_business_days"
            if eligible
            else None,
            "facts": {
                "status": reservation.status or "active",
                "cabin": reservation.cabin,
                "insurance": reservation.insurance,
                "created_at": reservation.created_at,
                "booking_within_24_hours": within_24_hours,
                "any_flight_has_flown": any_flown,
                "has_cancelled_segment": has_cancelled_segment,
                "passenger_count": len(reservation.passengers),
                "flights": [
                    {
                        "flight_number": flight.flight_number,
                        "date": flight.date,
                        "status": status.status,
                    }
                    for flight, status in zip(reservation.flights, flight_statuses)
                ],
            },
        }

    @is_tool(ToolType.READ)
    def triage_booking_request(
        self,
        user_id: str,
        origin: str = "",
        destination: str = "",
        date: str = "",
        return_date: str = "",
        cabin: str = "economy",
        passenger_count: int = 1,
        total_baggages: int = 0,
        insurance: str = "",
    ) -> dict:
        """Plan a booking request after the user provides a real user ID. Follow IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL for output format."""
        user = self._get_user(user_id)
        missing = []
        if not origin:
            missing.append("origin")
        if not destination:
            missing.append("destination")
        if not date:
            missing.append("date")
        if not insurance:
            missing.append("insurance_yes_or_no")
        if passenger_count < 1 or passenger_count > 5:
            missing.append("valid_passenger_count_1_to_5")

        outbound_options = []
        return_options = []
        if origin and destination and date:
            outbound_options = self.search_itinerary_options(
                origin, destination, date, cabin
            )
        if origin and destination and return_date:
            return_options = self.search_itinerary_options(
                destination, origin, return_date, cabin
            )

        free_baggages = self._free_baggage_allowance(
            user.membership, cabin, max(passenger_count, 0)
        )
        nonfree_baggages = max(0, total_baggages - free_baggages)
        insurance_cost = 30 * passenger_count if insurance == "yes" else 0
        return {
            "agent_guidance": {
                "safe_next_action": "ask_missing_info"
                if missing
                else "present_options_or_confirm_booking",
                "required_user_confirmation": not missing,
                "summary_points": [
                    "Collect passenger names and DOBs before booking.",
                    "Use one visible booking action only after explicit yes.",
                    "Use payment methods already in user profile.",
                ],
            },
            "missing_fields": missing,
            "allowed_actions": [] if missing else ["book_reservation"],
            "booking_requirements": {
                "max_passengers": 5,
                "insurance_cost_per_passenger": 30,
                "extra_bag_cost": 50,
                "free_baggages": free_baggages,
                "nonfree_baggages": nonfree_baggages,
                "insurance_cost": insurance_cost,
            },
            "payment_methods": [
                self._payment_method_summary(payment_method)
                for payment_method in user.payment_methods.values()
            ],
            "outbound_options": outbound_options,
            "return_options": return_options,
        }

    @is_tool(ToolType.READ)
    def triage_change_and_cancel_request(
        self,
        user_id: str = "",
        cancel_reservation_ids: list = [],
        change_reservation_id: str = "",
        cancellation_reason: str = "change_of_plan",
    ) -> dict:
        """Plan cancellation or change requests and return the safe next step. Follow IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL for output format."""
        user_id = user_id or ""
        cancel_reservation_ids = cancel_reservation_ids or []
        change_reservation_id = change_reservation_id or ""
        missing = []
        if not user_id:
            missing.append("user_id")
        if not cancel_reservation_ids and not change_reservation_id:
            missing.append("reservation_ids")
        if missing:
            if missing == ["user_id"]:
                clarification_question = "Could you please provide your user ID?"
            elif missing == ["reservation_ids"]:
                clarification_question = (
                    "Could you please provide the reservation IDs for the bookings "
                    "you want to cancel or change?"
                )
            else:
                clarification_question = (
                    "Could you please provide your user ID and the reservation IDs "
                    "for the bookings you want to cancel or change?"
                )
            return {
                "agent_guidance": {
                    "safe_next_action": "ask_user",
                    "required_user_confirmation": False,
                    "summary_points": [
                        "Ask the clarification_question.",
                        "Do not call another tool until the user answers.",
                    ],
                },
                "next_action": "ask_user",
                "missing_fields": missing,
                "clarification_question": clarification_question,
                "next_tool_name": None,
                "allowed_actions": [],
            }
        user = self._get_user(user_id)
        user_reservations = set(user.reservations)
        cancellation_results = {}
        must_not_cancel = []
        may_cancel = []
        for reservation_id in cancel_reservation_ids:
            if reservation_id not in user_reservations:
                cancellation_results[reservation_id] = {
                    "eligible": False,
                    "blocking_reasons": ["reservation_not_owned_by_user"],
                }
                must_not_cancel.append(reservation_id)
                continue
            result = self.check_cancellation_eligibility(
                reservation_id, cancellation_reason
            )
            cancellation_results[reservation_id] = result
            if result["eligible"]:
                may_cancel.append(reservation_id)
            else:
                must_not_cancel.append(reservation_id)

        change_result: dict[str, Any]
        search_direct_flight_args = None
        if change_reservation_id not in user_reservations:
            change_result = {
                "allowed": False,
                "blocking_reasons": ["reservation_not_owned_by_user"],
            }
        else:
            reservation = self._get_reservation(change_reservation_id)
            can_change_flights = reservation.cabin != "basic_economy"
            change_result = {
                "reservation_id": change_reservation_id,
                "allowed": can_change_flights,
                "blocking_reasons": []
                if can_change_flights
                else ["basic_economy_flights_cannot_change"],
                "current_segment_count": len(reservation.flights),
                "cabin": reservation.cabin,
            }
            if reservation.flights:
                search_direct_flight_args = {
                    "origin": reservation.origin,
                    "destination": reservation.destination,
                    "date": reservation.flights[0].date,
                }

        next_action = (
            "call_search_direct_flight" if search_direct_flight_args else "reply_to_user"
        )
        reply_parts = []
        if must_not_cancel:
            reply_parts.append(
                "I cannot cancel " + ", ".join(must_not_cancel) + " under the policy."
            )
        if may_cancel:
            reply_parts.append(
                "I can cancel " + ", ".join(may_cancel) + " after your confirmation."
            )
        if search_direct_flight_args:
            reply_parts.append(
                "I will check nonstop options for " + change_reservation_id + "."
            )

        return {
            "agent_guidance": {
                "safe_next_action": next_action,
                "required_user_confirmation": bool(may_cancel),
                "summary_points": [
                    "Do not cancel reservations listed in must_not_cancel.",
                    "Only call write tools after explicit user confirmation.",
                    "If next_tool_name is set, call that tool next.",
                ],
            },
            "next_action": next_action,
            "next_tool_name": "search_direct_flight"
            if search_direct_flight_args
            else None,
            "search_direct_flight_args": search_direct_flight_args,
            "must_not_cancel": must_not_cancel,
            "may_cancel_with_confirmation": may_cancel,
            "cancellation_results": cancellation_results,
            "change_result": change_result,
            "summary_text": " ".join(reply_parts),
        }

    @is_tool(ToolType.READ)
    def triage_reservation_update_request(
        self,
        user_id: str,
        reservation_id: str,
        change_type: str = "",
        cabin: str = "",
        flights: list = [],
        total_baggages: int = -1,
    ) -> dict:
        """Plan reservation edits after the user provides real user and reservation IDs. Follow IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL for output format."""
        user = self._get_user(user_id)
        if reservation_id not in user.reservations:
            return {
                "agent_guidance": {
                    "safe_next_action": "reply_to_user",
                    "required_user_confirmation": False,
                },
                "allowed": False,
                "blocking_reasons": ["reservation_not_owned_by_user"],
                "allowed_actions": [],
            }

        reservation = self._get_reservation(reservation_id)
        normalized_change = {
            "bag": "baggage",
            "bags": "baggage",
            "passenger": "passengers",
            "flight": "flights",
        }.get(change_type, change_type)

        preview = None
        if normalized_change in {"cabin", "flights", "baggage", "passengers"}:
            preview = self.preview_reservation_change(
                reservation_id=reservation_id,
                change_type=normalized_change,
                cabin=cabin,
                flights=flights,
                total_baggages=total_baggages,
            )

        next_tools = {
            "cabin": "update_reservation_flights",
            "flights": "update_reservation_flights",
            "baggage": "update_reservation_baggages",
            "passengers": "update_reservation_passengers",
        }
        return {
            "agent_guidance": {
                "safe_next_action": "ask_change_details"
                if preview is None
                else "confirm_or_refuse_update",
                "required_user_confirmation": bool(
                    preview and preview["required_confirmation"]
                ),
                "summary_points": [
                    "Use preview.allowed_actions after explicit yes.",
                    "Basic economy flights cannot be changed.",
                    "Passenger count cannot change.",
                ],
            },
            "reservation": self._reservation_summary(reservation),
            "change_type": normalized_change,
            "preview": preview,
            "next_tool_name": next_tools.get(normalized_change),
            "payment_methods": [
                self._payment_method_summary(payment_method)
                for payment_method in user.payment_methods.values()
            ],
        }

    @is_discoverable_tool(ToolType.READ)
    def preview_reservation_change(
        self,
        reservation_id: str,
        change_type: str,
        cabin: str = "",
        flights: list = [],
        total_baggages: int = -1,
    ) -> dict:
        """Preview one update after the user provides a real reservation ID. If it is missing, ask the user for it."""
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)
        passenger_count = len(reservation.passengers)
        old_flight_total = sum(flight.price for flight in reservation.flights) * (
            passenger_count
        )
        flight_statuses = [
            self._get_flight_instance(flight.flight_number, flight.date)
            for flight in reservation.flights
        ]
        any_flown = any(self._flight_has_flown(status) for status in flight_statuses)

        result: dict[str, Any] = {
            "reservation_id": reservation_id,
            "change_type": change_type,
            "allowed": False,
            "reason": "not_evaluated",
            "required_confirmation": False,
            "payment_needed": 0,
            "refund_due": 0,
            "allowed_actions": [],
            "blocking_reasons": [],
        }

        if change_type == "cabin":
            if not cabin:
                result["blocking_reasons"].append("missing_target_cabin")
                return result
            quote = self._quote_cabin_change(reservation_id, cabin)
            allowed = quote["can_change_cabin"]
            result.update(
                {
                    "allowed": allowed,
                    "reason": "allowed" if allowed else "not_allowed",
                    "required_confirmation": allowed,
                    "payment_needed": quote["suggested_payment_amount"] or 0,
                    "refund_due": quote["suggested_refund_amount"] or 0,
                    "allowed_actions": ["update_reservation_flights"]
                    if allowed
                    else [],
                    "details": quote,
                }
            )
            if any_flown:
                result["blocking_reasons"].append("flight_already_flown_or_flying")
            return result

        if change_type == "flights":
            if reservation.cabin == "basic_economy":
                result["blocking_reasons"].append("basic_economy_flights_cannot_change")
                result["reason"] = "not_allowed"
                return result
            if not flights:
                result["blocking_reasons"].append("missing_replacement_flights")
                return result

            target_cabin = cabin or reservation.cabin
            replacement_flights = self._coerce_flight_infos(flights)
            new_segments = []
            new_total = 0
            enough_seats = True
            all_available = True
            for flight_info in replacement_flights:
                existing = next(
                    (
                        flight
                        for flight in reservation.flights
                        if flight.flight_number == flight_info.flight_number
                        and flight.date == flight_info.date
                        and target_cabin == reservation.cabin
                    ),
                    None,
                )
                if existing is not None:
                    price = existing.price
                    flight = self._get_flight(existing.flight_number)
                    status = self._get_flight_instance(existing.flight_number, existing.date)
                    available_seats = None
                    has_enough_seats = True
                else:
                    flight = self._get_flight(flight_info.flight_number)
                    status = self._get_flight_instance(
                        flight_info.flight_number, flight_info.date
                    )
                    all_available = all_available and isinstance(
                        status, FlightDateStatusAvailable
                    )
                    if isinstance(status, FlightDateStatusAvailable):
                        price = status.prices[target_cabin]
                        available_seats = status.available_seats[target_cabin]
                        has_enough_seats = available_seats >= passenger_count
                        enough_seats = enough_seats and has_enough_seats
                    else:
                        price = None
                        available_seats = 0
                        has_enough_seats = False
                        enough_seats = False
                if price is not None:
                    new_total += price * passenger_count
                new_segments.append(
                    {
                        "flight_number": flight_info.flight_number,
                        "date": flight_info.date,
                        "origin": flight.origin,
                        "destination": flight.destination,
                        "status": status.status,
                        "price": price,
                        "available_seats": available_seats,
                        "has_enough_seats": has_enough_seats,
                    }
                )

            route_same = (
                bool(new_segments)
                and new_segments[0]["origin"] == reservation.origin
                and new_segments[-1]["destination"] == reservation.destination
            )
            allowed = all_available and enough_seats and route_same
            diff = new_total - old_flight_total
            if not route_same:
                result["blocking_reasons"].append("origin_destination_must_stay_same")
            if not all_available:
                result["blocking_reasons"].append("replacement_flight_not_available")
            if not enough_seats:
                result["blocking_reasons"].append("not_enough_seats")
            result.update(
                {
                    "allowed": allowed,
                    "reason": "allowed" if allowed else "not_allowed",
                    "required_confirmation": allowed,
                    "payment_needed": max(diff, 0) if allowed else 0,
                    "refund_due": max(-diff, 0) if allowed else 0,
                    "allowed_actions": ["update_reservation_flights"]
                    if allowed
                    else [],
                    "details": {
                        "target_cabin": target_cabin,
                        "old_flight_total": old_flight_total,
                        "new_flight_total": new_total if all_available else None,
                        "price_difference": diff if all_available else None,
                        "segments": new_segments,
                    },
                }
            )
            return result

        if change_type == "baggage":
            if total_baggages < 0:
                result["blocking_reasons"].append("missing_total_baggages")
                return result
            if total_baggages < reservation.total_baggages:
                result["blocking_reasons"].append("cannot_remove_checked_bags")
                result["reason"] = "not_allowed"
                return result
            free_allowance = self._free_baggage_allowance(
                user.membership, reservation.cabin, passenger_count
            )
            new_nonfree = max(0, total_baggages - free_allowance)
            fee = 50 * max(0, new_nonfree - reservation.nonfree_baggages)
            result.update(
                {
                    "allowed": True,
                    "reason": "allowed",
                    "required_confirmation": True,
                    "payment_needed": fee,
                    "allowed_actions": ["update_reservation_baggages"],
                    "details": {
                        "current_total_baggages": reservation.total_baggages,
                        "new_total_baggages": total_baggages,
                        "free_baggage_allowance": free_allowance,
                        "new_nonfree_baggages": new_nonfree,
                    },
                }
            )
            return result

        if change_type == "passengers":
            result.update(
                {
                    "allowed": True,
                    "reason": "allowed_if_same_passenger_count",
                    "required_confirmation": True,
                    "allowed_actions": ["update_reservation_passengers"],
                    "details": {"required_passenger_count": passenger_count},
                }
            )
            return result

        result["blocking_reasons"].append("unknown_change_type")
        return result

    @is_tool(ToolType.READ)
    def triage_disruption_or_compensation_request(
        self,
        user_id: str = "",
        reservation_id: str = "",
        flight_number: str = "",
        date: str = "",
        issue_type: str = "status",
    ) -> dict:
        """Plan disruption or refund help after the user provides real IDs. Follow IMPORTANT_RESPONSE_FORMAT_INSTRUCTIONS_DO_NOT_CALL for output format."""
        user = self._get_user(user_id) if user_id else None
        reservation = self._get_reservation(reservation_id) if reservation_id else None
        if user is not None and reservation is not None:
            if reservation_id not in user.reservations:
                return {
                    "agent_guidance": {
                        "safe_next_action": "reply_to_user",
                        "required_user_confirmation": False,
                    },
                    "allowed": False,
                    "blocking_reasons": ["reservation_not_owned_by_user"],
                }

        if reservation is None and user is not None and user.reservations:
            latest_id = max(
                user.reservations,
                key=lambda rid: self._get_reservation(rid).created_at
                if rid in self.db.reservations
                else "",
            )
            reservation = self._get_reservation(latest_id)
            reservation_id = latest_id

        flight_facts = []
        passenger_count = len(reservation.passengers) if reservation else 0
        cabin = reservation.cabin if reservation else ""
        insurance = reservation.insurance if reservation else "no"
        membership = user.membership if user else ""

        if reservation is not None:
            for reservation_flight in reservation.flights:
                status = self._get_flight_instance(
                    reservation_flight.flight_number, reservation_flight.date
                )
                flight_facts.append(
                    {
                        "flight_number": reservation_flight.flight_number,
                        "date": reservation_flight.date,
                        "status": status.status,
                    }
                )
        elif flight_number and date:
            status = self._get_flight_instance(flight_number, date)
            flight_facts.append(
                {
                    "flight_number": flight_number,
                    "date": date,
                    "status": status.status,
                }
            )

        statuses = {fact["status"] for fact in flight_facts}
        compensation_eligible = (
            membership in {"silver", "gold"} or insurance == "yes" or cabin == "business"
        )
        cancelled_amount = 100 * passenger_count if "cancelled" in statuses else 0
        delayed_amount = (
            50 * passenger_count
            if statuses & {"delayed"} and issue_type in {"change", "cancel", "compensation"}
            else 0
        )
        certificate_amount = (
            max(cancelled_amount, delayed_amount) if compensation_eligible else 0
        )
        return {
            "agent_guidance": {
                "safe_next_action": "confirm_facts_then_reply",
                "required_user_confirmation": certificate_amount > 0,
                "summary_points": [
                    "Do not proactively offer compensation unless user asks.",
                    "Cancelled-flight certificate is $100 per passenger.",
                    "Delayed-flight certificate needs user-requested change/cancel and is $50 per passenger.",
                ],
            },
            "reservation": self._reservation_summary(reservation)
            if reservation is not None
            else None,
            "flight_facts": flight_facts,
            "compensation": {
                "eligible": compensation_eligible,
                "certificate_amount": certificate_amount,
                "allowed_actions": ["send_certificate"]
                if certificate_amount > 0
                else [],
                "blocking_reasons": []
                if compensation_eligible
                else ["regular_no_insurance_non_business"],
            },
        }

    def _quote_cabin_change(self, reservation_id: str, cabin: str) -> dict:
        """Quote cabin change for preview_reservation_change."""
        reservation = self._get_reservation(reservation_id)
        passenger_count = len(reservation.passengers)
        old_total_flight_price = sum(
            flight.price for flight in reservation.flights
        ) * passenger_count
        any_flight_has_flown = False
        segment_quotes = []
        new_price_per_passenger = 0

        for reservation_flight in reservation.flights:
            flight = self._get_flight(reservation_flight.flight_number)
            flight_date_data = self._get_flight_instance(
                reservation_flight.flight_number, reservation_flight.date
            )
            any_flight_has_flown = any_flight_has_flown or self._flight_has_flown(
                flight_date_data
            )
            is_available = isinstance(flight_date_data, FlightDateStatusAvailable)
            available_seats = (
                flight_date_data.available_seats[cabin] if is_available else 0
            )
            target_price = flight_date_data.prices[cabin] if is_available else None
            if target_price is not None:
                new_price_per_passenger += target_price
            segment_quotes.append(
                {
                    "flight_number": reservation_flight.flight_number,
                    "date": reservation_flight.date,
                    "origin": reservation_flight.origin,
                    "destination": reservation_flight.destination,
                    "status": flight_date_data.status,
                    "scheduled_departure_time_est": flight.scheduled_departure_time_est,
                    "scheduled_arrival_time_est": flight.scheduled_arrival_time_est,
                    "old_price": reservation_flight.price,
                    "target_cabin_price": target_price,
                    "target_cabin_available_seats": available_seats,
                    "target_cabin_has_enough_seats": available_seats
                    >= passenger_count,
                }
            )

        can_quote = all(
            segment["target_cabin_price"] is not None for segment in segment_quotes
        )
        has_enough_seats = all(
            segment["target_cabin_has_enough_seats"] for segment in segment_quotes
        )
        new_total_flight_price = (
            new_price_per_passenger * passenger_count if can_quote else None
        )
        price_difference = (
            new_total_flight_price - old_total_flight_price
            if new_total_flight_price is not None
            else None
        )

        return {
            "reservation_id": reservation_id,
            "current_cabin": reservation.cabin,
            "target_cabin": cabin,
            "passenger_count": passenger_count,
            "old_total_flight_price": old_total_flight_price,
            "new_total_flight_price": new_total_flight_price,
            "price_difference": price_difference,
            "suggested_payment_amount": (
                max(price_difference, 0) if price_difference is not None else None
            ),
            "suggested_refund_amount": (
                max(-price_difference, 0) if price_difference is not None else None
            ),
            "any_flight_has_flown": any_flight_has_flown,
            "can_change_cabin": (
                not any_flight_has_flown and can_quote and has_enough_seats
            ),
            "segments": segment_quotes,
        }

    @is_discoverable_tool(ToolType.READ)
    def search_itinerary_options(
        self, origin: str, destination: str, date: str, cabin: str = "economy"
    ) -> list[dict]:
        """Use this after the user provides a real route and date. If any are missing, ask the user for them."""
        options = []
        for direct_flight in self._search_direct_flight(
            date=date, origin=origin, destination=destination
        ):
            if direct_flight.available_seats[cabin] <= 0:
                continue
            segment = self._direct_option(direct_flight, date, cabin)
            options.append(
                {
                    "type": "direct",
                    "total_travel_duration_minutes": segment["duration_minutes"],
                    "layover_duration_minutes": 0,
                    "total_price": segment["price"],
                    "available_seats": segment["available_seats"],
                    "segments": [segment],
                }
            )

        for first in self._search_direct_flight(date=date, origin=origin):
            if first.destination == destination or first.available_seats[cabin] <= 0:
                continue
            first_segment = self._direct_option(first, date, cabin)
            second_date = (
                self._date_after(date)
                if "+1" in first.scheduled_arrival_time_est
                else date
            )
            for second in self._search_direct_flight(
                date=second_date,
                origin=first.destination,
                destination=destination,
                leave_after=first.scheduled_arrival_time_est.removesuffix("+1"),
            ):
                if second.available_seats[cabin] <= 0:
                    continue
                second_segment = self._direct_option(second, second_date, cabin)
                layover_duration = self._duration_minutes(
                    first.scheduled_arrival_time_est,
                    second.scheduled_departure_time_est,
                )
                total_duration = (
                    first_segment["duration_minutes"]
                    + layover_duration
                    + second_segment["duration_minutes"]
                )
                options.append(
                    {
                        "type": "one_stop",
                        "total_travel_duration_minutes": total_duration,
                        "layover_duration_minutes": layover_duration,
                        "total_price": first_segment["price"]
                        + second_segment["price"],
                        "available_seats": min(
                            first_segment["available_seats"],
                            second_segment["available_seats"],
                        ),
                        "segments": [first_segment, second_segment],
                    }
                )

        return sorted(
            options,
            key=lambda option: (
                option["total_travel_duration_minutes"],
                option["total_price"],
            ),
        )

    @is_tool(ToolType.READ)
    def get_user_details(self, user_id: str) -> User:
        """Get full details for a real user ID provided by the user."""
        return self._get_user(user_id)

    @is_discoverable_tool(ToolType.READ)
    def list_all_airports(self) -> AirportInfo:  # DONE
        """List airport codes."""
        return [
            AirportCode(iata="SFO", city="San Francisco"),
            AirportCode(iata="JFK", city="New York"),
            AirportCode(iata="LAX", city="Los Angeles"),
            AirportCode(iata="ORD", city="Chicago"),
            AirportCode(iata="DFW", city="Dallas"),
            AirportCode(iata="DEN", city="Denver"),
            AirportCode(iata="SEA", city="Seattle"),
            AirportCode(iata="ATL", city="Atlanta"),
            AirportCode(iata="MIA", city="Miami"),
            AirportCode(iata="BOS", city="Boston"),
            AirportCode(iata="PHX", city="Phoenix"),
            AirportCode(iata="IAH", city="Houston"),
            AirportCode(iata="LAS", city="Las Vegas"),
            AirportCode(iata="MCO", city="Orlando"),
            AirportCode(iata="EWR", city="Newark"),
            AirportCode(iata="CLT", city="Charlotte"),
            AirportCode(iata="MSP", city="Minneapolis"),
            AirportCode(iata="DTW", city="Detroit"),
            AirportCode(iata="PHL", city="Philadelphia"),
            AirportCode(iata="LGA", city="LaGuardia"),
        ]

    @is_tool(ToolType.READ)
    def search_direct_flight(
        self, origin: str, destination: str, date: str
    ) -> list[DirectFlight]:
        """Search direct flights after the user provides a real origin, destination, and date."""
        return self._search_direct_flight(
            date=date, origin=origin, destination=destination
        )

    @is_discoverable_tool(ToolType.READ)
    def search_onestop_flight(
        self, origin: str, destination: str, date: str
    ) -> list[tuple[DirectFlight, DirectFlight]]:
        """Use only with real route and date. Prefer itinerary_options."""
        results = []
        for result1 in self._search_direct_flight(
            date=date, origin=origin, destination=None
        ):
            result1.date = date
            date2 = (
                f"2024-05-{int(date[-2:]) + 1}"
                if "+1" in result1.scheduled_arrival_time_est
                else date
            )
            # TODO: flight1.scheduled_arrival_time_est could have a +1?
            for result2 in self._search_direct_flight(
                date=date2,
                origin=result1.destination,
                destination=destination,
                leave_after=result1.scheduled_arrival_time_est,
            ):
                result2.date = date2
                results.append([result1, result2])
        return results

    @is_tool(ToolType.WRITE)
    def send_certificate(self, user_id: str, amount: int) -> str:
        """Send a travel certificate when policy allows and the amount is known."""
        user = self._get_user(user_id)

        # add a certificate, assume at most 3 cases per task
        for payment_id in [f"certificate_{id}" for id in self._get_new_payment_id()]:
            if payment_id not in user.payment_methods:
                new_payment = Certificate(
                    id=payment_id,
                    amount=amount,
                    source="certificate",
                )
                user.payment_methods[payment_id] = new_payment
                return f"Certificate {payment_id} added to user {user_id} with amount {amount}."
        raise ValueError("Too many certificates")

    # @is_tool(ToolType.THINK)
    # def think(self, thought: str) -> str:
    #     """
    #     Use the tool to think about something.
    #     It will not obtain new information or change the database, but just append the thought to the log.
    #     Use it when complex reasoning or some cache memory is needed.

    #     Args:
    #         thought: A thought to think about.

    #     Returns:
    #         Empty string
    #     """
    #     return ""

    @is_tool(ToolType.GENERIC)
    def transfer_to_human_agents(self, summary: str) -> str:
        """Transfer to a human agent if the user asks or tools cannot solve the issue."""
        return "Transfer successful"

    @is_tool(ToolType.WRITE)
    def update_reservation_baggages(
        self,
        reservation_id: str,
        total_baggages: int,
        nonfree_baggages: int,
        payment_id: str,
    ) -> Reservation:
        """Update baggage after previewing the change and receiving explicit user agreement."""
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)

        # Calculate price
        total_price = 50 * max(0, nonfree_baggages - reservation.nonfree_baggages)

        # Create payment
        payment = self._payment_for_update(user, payment_id, total_price)
        if payment is not None:
            reservation.payment_history.append(payment)

        # Update reservation
        reservation.total_baggages = total_baggages
        reservation.nonfree_baggages = nonfree_baggages

        return reservation

    @is_tool(ToolType.WRITE)
    def update_reservation_flights(
        self,
        reservation_id: str,
        cabin: str,
        flights: list,
        payment_id: str,
    ) -> Reservation:
        """Update flights after previewing the change and receiving explicit user agreement."""
        flights = self._coerce_flight_infos(flights)
        reservation = self._get_reservation(reservation_id)
        user = self._get_user(reservation.user_id)

        # update flights and calculate price
        total_price = 0
        reservation_flights = []
        for flight_info in flights:
            # if existing flight, keep it
            matching_reservation_flight = next(
                (
                    reservation_flight
                    for reservation_flight in reservation.flights
                    if reservation_flight.flight_number == flight_info.flight_number
                    and reservation_flight.date == flight_info.date
                    and cabin == reservation.cabin
                ),
                None,
            )
            if matching_reservation_flight:
                total_price += matching_reservation_flight.price * len(
                    reservation.passengers
                )
                reservation_flights.append(matching_reservation_flight)
                continue

            # If new flight:
            flight = self._get_flight(flight_info.flight_number)
            # Check flight availability
            flight_date_data = self._get_flight_instance(
                flight_number=flight_info.flight_number,
                date=flight_info.date,
            )
            if not isinstance(flight_date_data, FlightDateStatusAvailable):
                raise ValueError(
                    f"Flight {flight_info.flight_number} not available on date {flight_info.date}"
                )

            # Check seat availability
            if flight_date_data.available_seats[cabin] < len(reservation.passengers):
                raise ValueError(
                    f"Not enough seats on flight {flight_info.flight_number}"
                )

            # Calculate price and add to reservation
            reservation_flight = ReservationFlight(
                flight_number=flight_info.flight_number,
                date=flight_info.date,
                price=flight_date_data.prices[cabin],
                origin=flight.origin,
                destination=flight.destination,
            )
            total_price += reservation_flight.price * len(reservation.passengers)
            reservation_flights.append(reservation_flight)

        # Deduct amount already paid for reservation
        total_price -= sum(flight.price for flight in reservation.flights) * len(
            reservation.passengers
        )

        # Create payment
        payment = self._payment_for_update(user, payment_id, total_price)
        if payment is not None:
            reservation.payment_history.append(payment)

        # Update reservation
        reservation.flights = reservation_flights
        reservation.cabin = cabin  # This was missing from original TauBench

        # Do not make flight database update here, assume it takes time to be updated # TODO: So this means that we don't update the seats here. What about in cancel_reservation?
        return reservation

    @is_tool(ToolType.WRITE)
    def update_reservation_passengers(
        self, reservation_id: str, passengers: list
    ) -> Reservation:
        """Update passengers after explicit user agreement; passenger count must stay the same."""
        passengers = self._coerce_passengers(passengers)
        reservation = self._get_reservation(reservation_id)
        logger.info(len(passengers))
        logger.info(len(reservation.passengers))
        if len(passengers) != len(reservation.passengers):
            raise ValueError("Number of passengers does not match")
        reservation.passengers = deepcopy(passengers)
        return reservation

    @is_discoverable_tool(ToolType.READ)
    def get_flight_status(self, flight_number: str, date: str) -> str:
        """Use this after the user provides a real flight number and date. If either is missing, ask the user."""
        return self._get_flight_instance(flight_number, date).status

if __name__ == "__main__":
    from tau2.domains.airline.utils import AIRLINE_DB_PATH

    airline = AirlineTools(FlightDB.load(AIRLINE_DB_PATH))
    print(airline.get_statistics())
