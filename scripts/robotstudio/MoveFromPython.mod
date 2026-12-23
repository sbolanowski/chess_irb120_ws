MODULE MoveFromPython

    VAR socketdev serverSocket;
    VAR socketdev clientSocket;

    VAR string msg;
    VAR string fieldX;
    VAR string fieldY;
    VAR string fieldZ;

    VAR num x1;
    VAR num y1;
    VAR num z1;

    VAR robtarget targetPose;
    VAR bool conversionOK;


PROC start_board_module()

    SocketCreate serverSocket;
    SocketBind serverSocket, "0.0.0.0", 5001;
    SocketListen serverSocket;

    TPWrite "Waiting for Python connection...";

    WHILE TRUE DO

        SocketAccept serverSocket, clientSocket;

        TPWrite "Python connected";

        WHILE TRUE DO

            msg := "";

            SocketReceive clientSocket \Str:=msg;

            ! ==========================================
            ! CHECK COMMAND
            ! ==========================================

            IF StrPart(msg, 1, 4) = "MOVE" THEN

                fieldX := StrPart(msg, 5, 12);
                fieldY := StrPart(msg, 17, 12);
                fieldZ := StrPart(msg, 29, 12);

                conversionOK := TRUE;

                ! ======================================
                ! CONVERT COORDINATES
                ! ======================================

                IF NOT StrToVal(fieldX, x1) THEN
                    conversionOK := FALSE;
                ENDIF

                IF NOT StrToVal(fieldY, y1) THEN
                    conversionOK := FALSE;
                ENDIF

                IF NOT StrToVal(fieldZ, z1) THEN
                    conversionOK := FALSE;
                ENDIF

                ! ======================================
                ! CHECK CONVERSION
                ! ======================================

                IF conversionOK THEN

                    ! Check movement limits

                    IF x1 >= -1000 AND x1 <= 1000 AND
                       y1 >= -1000 AND y1 <= 1000 AND
                       z1 >= 0 AND z1 <= 1000 THEN

                        ! Retrieve current orientation
                        targetPose := CRobT(\Tool:=tool0 \WObj:=wobj0);

                        ! Update position
                        targetPose.trans.x := x1;
                        targetPose.trans.y := y1;
                        targetPose.trans.z := z1;

                        ! Execute move
                        MoveL targetPose, v50, fine, tool0\WObj:=wobj0;

                        SocketSend clientSocket \Str:="OK;";

                    ELSE

                        SocketSend clientSocket \Str:="ERROR:COORDINATES;";

                    ENDIF

                ELSE

                    SocketSend clientSocket \Str:="ERROR:FORMAT;";

                ENDIF

            ELSE

                SocketSend clientSocket \Str:="ERROR:COMMAND;";

            ENDIF

        ENDWHILE

        SocketClose clientSocket;

    ENDWHILE

ENDPROC


ENDMODULE
