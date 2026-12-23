MODULE PickPlaceServer

    ! =====================================================
    ! 1. GENERAL CONFIGURATION
    ! =====================================================

    CONST string ROBOT_IP_G4 := "127.0.0.1";
    CONST num PORT_G4 := 5001;

    CONST num Z_SAFETY := 250;

    ! Motion speeds.
    CONST speeddata vApproach_G4 := [100,100,100,100];
    CONST speeddata vDescent_G4 := [50,50,50,50];
    CONST speeddata vAscent := [80,50,100,100];

    ! TCP orientation during PICK & PLACE.
    ! Must match the calibrated working orientation.
    CONST orient qWork := [0,0,1,0];

    ! Initial Home position clear of the board.
    ! Teach this position directly with the robot.
    PERS robtarget pHome_G4 := [[120,-300,300],
        [0,0,1,0],[0,0,0,0],
        [9E9,9E9,9E9,9E9,9E9,9E9]];


    ! =====================================================
    ! 2. COMMUNICATION VARIABLES
    ! =====================================================

    VAR socketdev serverSocket_G4;
    VAR socketdev clientSocket_G4;

    VAR string message_G4;
    VAR string ch;

    VAR bool messageTooLong_G4;
    VAR bool gameOver;
    VAR bool validData;

    ! =====================================================
    ! 3. COORDINATE VARIABLES
    ! =====================================================

    VAR num x_Origin;
    VAR num y_Origin;
    VAR num z_Origin;

    VAR num x_Dest;
    VAR num y_Dest;
    VAR num z_Dest;

    VAR robtarget pOriginSafe;
    VAR robtarget pOrigin_G4;

    VAR robtarget pDestSafe;
    VAR robtarget pDest_G4;


    ! =====================================================
    ! 4. MAIN PROCEDURE
    ! =====================================================

    PROC main_G4()

        VAR string message_G4;
        VAR bool messageTooLong_G4;

        ! ------------------------------------------------
        ! INITIALIZE SERVER
        ! ------------------------------------------------

        SocketCreate serverSocket_G4;

        SocketBind serverSocket_G4, "127.0.0.1", 5001;

        SocketListen serverSocket_G4;

        TPWrite "Pick & Place Server started";
        TPWrite "Waiting for Python connection...";

        SocketAccept serverSocket_G4, clientSocket_G4;

        TPWrite "Python connected";

        ! ------------------------------------------------
        ! COMMAND RECEPTION LOOP
        ! ------------------------------------------------

        WHILE TRUE DO

            message_G4 := "";
            messageTooLong_G4 := FALSE;

            ! Receive a complete message up to ';'

            ReceiveMessage_G4 message_G4, messageTooLong_G4;

            ! --------------------------------------------
            ! CHECK LENGTH
            ! --------------------------------------------

            IF messageTooLong_G4 THEN

                SocketSend clientSocket_G4
                    \Str:="ERROR_LENGTH;";

            ELSE

                TPWrite "Message received:";
                TPWrite message_G4;

                ! ----------------------------------------
                ! PICK & PLACE MOVE
                ! ----------------------------------------

                IF StrPart(message_G4,1,5) = "MOVE," THEN

                    IF ParseCommand(message_G4) THEN

                        ! Execute the full movement:
                        ! origin -> destination -> Home

                        ExecutePickPlace_G4;

                        ! Confirm the robot is ready
                        SocketSend clientSocket_G4
                            \Str:="READY;";

                    ELSE

                        SocketSend clientSocket_G4
                            \Str:="ERROR_COORDINATES;";

                    ENDIF

                ! ----------------------------------------
                ! END OF MOVE
                ! ----------------------------------------

                ELSEIF message_G4 = "END_MOVE" THEN

                    TPWrite "Move completed";

                    SocketSend clientSocket_G4
                        \Str:="END_MOVE;";

                ! ----------------------------------------
                ! END OF GAME
                ! ----------------------------------------

                ELSEIF message_G4 = "END_GAME" THEN

                    TPWrite "Ending game";

                    SocketSend clientSocket_G4
                        \Str:="END_GAME;";

                    EXIT;

                ! ----------------------------------------
                ! UNKNOWN MESSAGE
                ! ----------------------------------------

                ELSE

                    SocketSend clientSocket_G4
                        \Str:="ERROR_COMMAND;";

                ENDIF

            ENDIF

        ENDWHILE

        ! ------------------------------------------------
        ! CLOSE COMMUNICATION
        ! ------------------------------------------------

        SocketClose clientSocket_G4;
        SocketClose serverSocket_G4;

        TPWrite "Server closed";

    ENDPROC


    ! =====================================================
    ! 6. DELIMITED TCP RECEPTION
    ! =====================================================

    PROC ReceiveMessage_G4(
        VAR string result,
        VAR bool messageTooLong_G4)

        VAR bool finished;

        result := "";
        messageTooLong_G4 := FALSE;
        finished := FALSE;

        WHILE NOT finished DO

            ch := "";

            ! Read exactly one byte.
            SocketReceive clientSocket_G4
                \Str:=ch
                \ReadNoOfBytes:=1
                \Time:=WAIT_MAX;

            IF ch = ";" THEN

                finished := TRUE;

            ELSE

                ! Maximum limit of 80 characters.
                IF NOT messageTooLong_G4 THEN

                    IF StrLen(result) < 80 THEN

                        result := result + ch;

                    ELSE

                        ! Discard the rest of message_G4.
                        messageTooLong_G4 := TRUE;

                        result := "";

                    ENDIF

                ENDIF

            ENDIF

        ENDWHILE

    ENDPROC


    ! =====================================================
    ! 7. PARSING THE MOVE COMMAND
    ! =====================================================

    FUNC bool ParseCommand(string text)

        VAR num startIdx;
        VAR num commaPos;
        VAR num length;
        VAR string field;

        startIdx := 6;
        length := StrLen(text);

        ! ---------------------------------------------
        ! ORIGIN X
        ! ---------------------------------------------

        commaPos := StrFind(text,startIdx,",");

        IF commaPos > length
            RETURN FALSE;

        field := StrPart(text,startIdx,commaPos-startIdx);

        IF NOT StrToVal(field,x_Origin)
            RETURN FALSE;

        startIdx := commaPos+1;


        ! ---------------------------------------------
        ! ORIGIN Y
        ! ---------------------------------------------

        commaPos := StrFind(text,startIdx,",");

        IF commaPos > length
            RETURN FALSE;

        field := StrPart(text,startIdx,commaPos-startIdx);

        IF NOT StrToVal(field,y_Origin)
            RETURN FALSE;

        startIdx := commaPos+1;


        ! ---------------------------------------------
        ! ORIGIN Z
        ! ---------------------------------------------

        commaPos := StrFind(text,startIdx,",");

        IF commaPos > length
            RETURN FALSE;

        field := StrPart(text,startIdx,commaPos-startIdx);

        IF NOT StrToVal(field,z_Origin)
            RETURN FALSE;

        startIdx := commaPos+1;


        ! ---------------------------------------------
        ! DESTINATION X
        ! ---------------------------------------------

        commaPos := StrFind(text,startIdx,",");

        IF commaPos > length
            RETURN FALSE;

        field := StrPart(text,startIdx,commaPos-startIdx);

        IF NOT StrToVal(field,x_Dest)
            RETURN FALSE;

        startIdx := commaPos+1;


        ! ---------------------------------------------
        ! DESTINATION Y
        ! ---------------------------------------------

        commaPos := StrFind(text,startIdx,",");

        IF commaPos > length
            RETURN FALSE;

        field := StrPart(text,startIdx,commaPos-startIdx);

        IF NOT StrToVal(field,y_Dest)
            RETURN FALSE;

        startIdx := commaPos+1;


        ! ---------------------------------------------
        ! DESTINATION Z (LAST FIELD)
        ! ---------------------------------------------

        commaPos := StrFind(text,startIdx,",");

        ! No additional comma should exist.
        IF commaPos <= length
            RETURN FALSE;

        field := StrPart(text,startIdx,length-startIdx+1);

        IF NOT StrToVal(field,z_Dest)
            RETURN FALSE;


        ! ---------------------------------------------
        ! HEIGHT VALIDATION
        ! ---------------------------------------------

        IF z_Origin <= 0 OR z_Origin >= Z_SAFETY
            RETURN FALSE;

        IF z_Dest <= 0 OR z_Dest >= Z_SAFETY
            RETURN FALSE;

        RETURN TRUE;

    ENDFUNC


    ! =====================================================
    ! 8. TARGET CREATION
    ! =====================================================

    PROC CreateTargets()

        ! Origin approach.
        pOriginSafe := [
            [x_Origin,y_Origin,Z_SAFETY],
            qWork,
            [0,0,0,0],
            [9E9,9E9,9E9,9E9,9E9,9E9]];

        ! Exact pick position.
        pOrigin_G4 := [
            [x_Origin,y_Origin,z_Origin],
            qWork,
            [0,0,0,0],
            [9E9,9E9,9E9,9E9,9E9,9E9]];

        ! Destination approach.
        pDestSafe := [
            [x_Dest,y_Dest,Z_SAFETY],
            qWork,
            [0,0,0,0],
            [9E9,9E9,9E9,9E9,9E9,9E9]];

        ! Exact place position.
        pDest_G4 := [
            [x_Dest,y_Dest,z_Dest],
            qWork,
            [0,0,0,0],
            [9E9,9E9,9E9,9E9,9E9,9E9]];

    ENDPROC


    ! =====================================================
    ! 9. PICK & PLACE EXECUTION
    ! =====================================================

    PROC ExecutePickPlace_G4()

        CreateTargets;


        ! ---------------------------------------------
        ! PICK
        ! ---------------------------------------------

        TPWrite "PICK: Approaching origin";

        ! Joint move to Z = 250 mm.
        MoveJ pOriginSafe,
            vApproach_G4,
            fine,
            tool0\WObj:=wobj0;

        ! Slow linear descent to the piece.
        MoveL pOrigin_G4,
            vDescent_G4,
            fine,
            tool0\WObj:=wobj0;

        ! Activate vacuum gripper (map DO_Vacuum to controller I/O signal).
        SetDO DO_Vacuum,1;

        WaitTime 0.5;

        ! Linear ascent to Z = 250 mm.
        MoveL pOriginSafe,
            vAscent,
            fine,
            tool0\WObj:=wobj0;


        ! ---------------------------------------------
        ! TRANSIT
        ! ---------------------------------------------

        TPWrite "Moving piece";

        ! Joint move to safe destination.
        MoveJ pDestSafe,
            vApproach_G4,
            fine,
            tool0\WObj:=wobj0;


        ! ---------------------------------------------
        ! PLACE
        ! ---------------------------------------------

        TPWrite "PLACE: Placing piece";

        ! Slow linear descent.
        MoveL pDest_G4,
            vDescent_G4,
            fine,
            tool0\WObj:=wobj0;

        ! Deactivate vacuum gripper.
        SetDO DO_Vacuum,0;

        WaitTime 0.3;

        ! Linear ascent to Z = 250 mm.
        MoveL pDestSafe,
            vAscent,
            fine,
            tool0\WObj:=wobj0;


        ! ---------------------------------------------
        ! RETURN TO HOME
        ! ---------------------------------------------

        TPWrite "Returning to HOME";

        MoveJ pHome_G4,
            vApproach_G4,
            fine,
            tool0\WObj:=wobj0;

    ENDPROC

ENDMODULE
